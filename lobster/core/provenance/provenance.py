"""
Provenance tracking utilities for the modular DataManager architecture.

This module provides PROV-inspired provenance tracking for complete
reproducibility and audit trail of data processing operations.

Supports optional disk persistence via session_dir parameter for
cross-session notebook export and crash recovery.
"""

import datetime
import hashlib
import json
import logging
import os
import uuid
import warnings
from pathlib import Path

# Import for IR support (TYPE_CHECKING to avoid circular import)
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import anndata

from lobster.core.utils.h5ad_utils import sanitize_value

# A session record written by this version carries this key in its metadata.json.
# A record without it was written by an earlier version ("migrated"); the version
# string cannot tell, as a build keeps its number until the next release.
RECORD_FORMAT_KEY = "record_format"
# Tools that read an input file themselves (not through load_modality); their
# step keeps the file's record as ``loaded_file`` (DataManagerV2.note_file_import).
FILE_IMPORT_TOOLS = frozenset({"import_bulk_counts"})
RECORD_FORMAT = "lobster-1.3"


def _file_sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def provenance_uns(adata) -> Dict[str, Any]:
    """``adata.uns["provenance"]`` as a dict, created when absent.

    The adapter writes its record under ``"adapter"``, the tracker its
    activities, entities and agents. Data written by an earlier version may hold
    a list of adapter records; it is kept under ``"adapter_records"``.
    """
    current = adata.uns.get("provenance")
    if isinstance(current, dict):
        return current
    record = {} if current is None else {"adapter_records": current}
    adata.uns["provenance"] = record
    return record


if TYPE_CHECKING:
    from lobster.core.provenance.analysis_ir import AnalysisStep

logger = logging.getLogger(__name__)


class ProvenanceTracker:
    """
    PROV-inspired provenance tracking system.

    This class tracks data processing activities, entities, and agents
    to provide a complete audit trail and enable reproducibility.
    """

    def __init__(
        self,
        namespace: str = "lobster",
        session_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize the provenance tracker.

        Args:
            namespace: Namespace for provenance identifiers
            session_dir: Optional path to session directory for disk persistence.
                        When provided, activities are persisted to provenance.jsonl
                        and restored on init. When None, persistence is disabled
                        (backward compatible default).
        """
        self.namespace = namespace
        self.activities: List[Dict[str, Any]] = []
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.agents: Dict[str, Dict[str, Any]] = {}
        self.logger = logger
        self._software_versions_cache: Optional[Dict[str, str]] = None
        # Set when a record an earlier version wrote was loaded: where it came from
        self._origin: Optional[Dict[str, Any]] = None

        # Disk persistence attributes
        if session_dir is not None:
            self.session_dir: Optional[Path] = Path(session_dir)
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self._provenance_file: Optional[Path] = (
                self.session_dir / "provenance.jsonl"
            )
            self._metadata_file: Optional[Path] = self.session_dir / "metadata.json"
            self._created_at = datetime.datetime.now(datetime.timezone.utc)
            # Load existing activities from disk
            self._load_from_disk()
        else:
            self.session_dir = None
            self._provenance_file = None
            self._metadata_file = None
            self._created_at = None

    def _load_from_disk(self, path: Optional[Path] = None) -> None:
        """
        Load activities from JSONL file.

        Implements line-independent recovery: corrupt lines are skipped with
        warnings, remaining activities are loaded. Empty files handled gracefully.
        Idempotent: an activity whose id is already held is not added again.

        Args:
            path: Optional explicit path to load from. If None, uses self._provenance_file.
                  This allows loading from a different session's provenance file
                  during session restoration.
        """
        target_path = path or self._provenance_file
        if not target_path or not target_path.exists():
            return  # Empty file or no file = no activities

        # An activity id is unique, so loading a file the tracker already holds (or the
        # same file twice) adds nothing instead of repeating every step.
        held = {activity.get("id") for activity in self.activities}
        before = len(self.activities)

        with open(target_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue  # Skip empty lines

                try:
                    data = json.loads(line)
                    version = data.pop("v", None)
                    if version != 1:
                        warnings.warn(
                            f"Skipping provenance line {line_num}: "
                            f"unknown schema version {version}"
                        )
                        continue

                    # Reconstruct AnalysisStep from IR dict if present
                    if data.get("ir") is not None:
                        from lobster.core.provenance.analysis_ir import AnalysisStep

                        data["ir"] = AnalysisStep.from_dict(data["ir"])

                    activity_id = data.get("id")
                    if activity_id is not None:
                        if activity_id in held:
                            continue
                        held.add(activity_id)
                    self.activities.append(data)
                    self._entity_of_loaded_file(data)

                except (json.JSONDecodeError, Exception) as e:
                    warnings.warn(f"Skipping corrupt provenance line {line_num}: {e}")
                    continue  # Line-independent recovery

        if len(self.activities) > before:
            self._note_origin(target_path.parent / "metadata.json")

    def _note_origin(self, metadata_file: Path) -> None:
        """Remember that a loaded record was written by an earlier version.

        Read once per tracker: the first record without the format key decides.
        An unreadable or absent metadata.json counts as an earlier version too,
        which can only remove a verdict, never grant one.
        """
        if self._origin is not None:
            return
        try:
            data = json.loads(metadata_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict) and data.get(RECORD_FORMAT_KEY):
            return
        versions = data.get("software_versions") if isinstance(data, dict) else None
        if isinstance(versions, dict):
            self._origin = {
                "source": "metadata.json",
                "lobster": versions.get("lobster"),
                "software_versions": versions,
            }
        else:
            self._origin = {
                "source": "unknown (metadata unreadable)",
                "lobster": None,
                "software_versions": None,
            }

    def migrated_from(self) -> Optional[Dict[str, Any]]:
        """Where the record came from when an earlier version wrote it, else None."""
        return dict(self._origin) if self._origin is not None else None

    def _entity_of_loaded_file(self, activity: Dict[str, Any]) -> None:
        """A restored load step brings back the entity that names the file it read.

        Entities are not written to disk; the step keeps the file's name, SHA-256 and
        size, so a later process can still say which file the session loaded.
        """
        params = activity.get("parameters") or {}
        file = params.get("loaded_file")
        if activity.get("type") == "import_anchor" and isinstance(file, dict):
            self._restore_anchor(params, file)
            return
        if not isinstance(file, dict):
            return
        if activity.get("type") == "load_dataset":
            name = params.get("name")
        elif activity.get("type") in FILE_IMPORT_TOOLS:  # read the file itself
            name = params.get("modality_name")
        else:
            return
        for entity in self.entities.values():
            held = (entity.get("metadata") or {}).get("loaded_file") or {}
            if held.get("sha256") == file.get("sha256") and (
                entity["metadata"].get("modality_name") == name
            ):
                return
        if isinstance(file.get("size"), str) and file["size"].isdigit():
            file = {**file, "size": int(file["size"])}  # parameters are stored as text
        self.create_entity(
            entity_type="modality_data",
            metadata={
                "modality_name": name,
                "adapter": params.get("adapter"),
                "loaded_file": file,
            },
        )

    def _restore_anchor(self, params: Dict[str, Any], file: Dict[str, Any]) -> None:
        """Bring back an import's anchor, as far as the files on disk still hold it.

        The record is trusted only where the file it names is read back: the raw file
        must have the recorded SHA-256; an auto-save or a sample file that does not is
        left out, so the anchor never names a file that is not what was written.
        """
        folder = self.session_dir
        if (
            folder is None
            or len(folder.parents) < 3
            or folder.parent.name != "sessions"
        ):
            return
        data = folder.parents[2] / "data"

        def holds(name: Any, sha256: Any = None) -> bool:
            path = data / str(name)
            if not path.is_file():
                return False
            return sha256 is None or _file_sha256(path) == sha256

        if not holds(file.get("name"), file.get("sha256")):
            return
        file = dict(file)
        if isinstance(file.get("size"), str) and file["size"].isdigit():
            file["size"] = int(file["size"])  # parameters are stored as text
        auto = file.get("autosave")
        if isinstance(auto, dict) and not holds(auto.get("name"), auto.get("sha256")):
            del file["autosave"]
        if isinstance(file.get("samples"), list):
            file["samples"] = [n for n in file["samples"] if holds(n)]
        for entity in self.entities.values():
            meta = entity.get("metadata") or {}
            if (meta.get("loaded_file") or {}).get("sha256") == file["sha256"] and (
                meta.get("modality_name") == params.get("name")
            ):
                meta["loaded_file"] = file
                return
        self.create_entity(
            entity_type="modality_data",
            metadata={
                "modality_name": params.get("name"),
                "adapter": params.get("adapter"),
                "loaded_file": file,
            },
        )

    def _persist_activity(self, activity: Dict[str, Any]) -> None:
        """
        Append activity to JSONL file with crash-safe write.

        Each activity is written as a single JSON line with schema version.
        Uses fsync for durability - at most one trailing line lost on crash.

        Args:
            activity: Activity dict to persist (already has IR serialized to dict)
        """
        if not self._provenance_file:
            return  # Persistence disabled

        # Safety net: recreate dir if deleted during session
        self._provenance_file.parent.mkdir(parents=True, exist_ok=True)

        # Prepare line with schema version
        line = {"v": 1, **activity}

        # Crash-safe append
        with open(self._provenance_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())

        # Update session metadata
        self._write_session_metadata()

    def _write_session_metadata(self) -> None:
        """
        Write metadata.json alongside provenance.jsonl.

        Contains timestamps, activity count, and software versions for
        session discovery and debugging.
        """
        if not self.session_dir:
            return

        metadata = {
            "created_at": self._created_at.isoformat() if self._created_at else None,
            "last_modified": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "activity_count": len(self.activities),
            "software_versions": self._get_software_versions(),
        }
        if self._origin is None:
            metadata[RECORD_FORMAT_KEY] = RECORD_FORMAT
        elif self._origin["software_versions"] is not None:
            # the versions that wrote the record stay; this build wrote none of it
            metadata["software_versions"] = self._origin["software_versions"]
        else:
            del metadata["software_versions"]

        with open(self._metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def attach_session_dir(self, session_dir: Union[str, Path]) -> Path:
        """
        Enable disk persistence on a tracker that was created without it.

        Activities recorded *before* this call are already in ``self.activities`` but were
        never written, so they are flushed now. Without that flush, attaching late would
        silently lose the head of the session -- which is the same class of quiet data loss
        this method exists to fix.

        Needed because a tracker constructed with ``session_dir=None`` disables persistence
        with no warning, and a caller cannot always know the session directory at
        construction time: ``AgentClient`` computes it *after* accepting an injected
        ``DataManagerV2``. Without attachment, activities remain in memory and
        are not persisted across process exits.

        Idempotent: re-attaching the same directory does not duplicate lines, because the
        file is reloaded and the already-written activities are recognised by count.

        Args:
            session_dir: Directory to persist into. Created if absent.

        Returns:
            Path to the provenance file now in use.
        """
        session_dir = Path(session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)
        target = session_dir / "provenance.jsonl"

        # Already persisting here: nothing to do. Returning early keeps this idempotent
        # rather than re-appending the in-memory list on every call.
        if self._provenance_file is not None and self._provenance_file == target:
            return target

        pending = list(self.activities)

        self.session_dir = session_dir
        self._provenance_file = target
        self._metadata_file = session_dir / "metadata.json"
        if self._created_at is None:
            self._created_at = datetime.datetime.now(datetime.timezone.utc)

        # Pick up anything a previous process left here, then re-add what this process has
        # buffered. Loading first means a resumed session keeps its history.
        self.activities = []
        self._load_from_disk()
        already_on_disk = len(self.activities)

        on_disk = {activity.get("id") for activity in self.activities}
        flushed = 0
        for activity in pending:
            if activity.get("id") is not None and activity.get("id") in on_disk:
                continue  # the file already holds it: not added, not written again
            self.activities.append(activity)
            self._persist_activity(activity)
            flushed += 1

        self.logger.info(
            "Provenance persistence attached at %s "
            "(%d activity(ies) flushed from memory, %d already on disk)",
            target,
            flushed,
            already_on_disk,
        )
        return target

    @property
    def provenance_path(self) -> Optional[Path]:
        """
        Path to provenance.jsonl file, or None if persistence disabled.

        Enables external consumers (e.g., cloud S3 sync) to locate the
        provenance file without knowing internal naming conventions.

        Returns:
            Path to provenance.jsonl when session_dir is set, None otherwise
        """
        return self._provenance_file

    def get_summary(self) -> Dict[str, Any]:
        """
        Return compact provenance statistics for API responses.

        Designed for cloud consumption without serializing full activity list.
        Recomputes on each call (stateless, simple).

        Returns:
            Dict with keys:
            - activity_count: int
            - tools_used: list[str] (unique activity types)
            - agents_used: list[str] (unique agent names)
            - has_ir: bool (any activity has non-None IR)
            - can_export_notebook: bool (alias for has_ir)
        """
        tools_used = list(set(a["type"] for a in self.activities))
        agents_used = list(set(a["agent"] for a in self.activities))
        has_ir = any(a.get("ir") is not None for a in self.activities)

        return {
            "activity_count": len(self.activities),
            "tools_used": tools_used,
            "agents_used": agents_used,
            "has_ir": has_ir,
            "can_export_notebook": has_ir,
        }

    #: IR entity names that are code-local variables rather than artifacts. Analysis tools
    #: emit these because their `code_template` operates on a variable called `adata`; the
    #: modality it actually refers to lives in `parameters["modality_name"]`. Lifting the
    #: IR verbatim would therefore produce a DAG whose nodes are all one variable —
    #: **wrong**, not merely incomplete.
    _PLACEHOLDER_ENTITIES = frozenset({"adata", "mdata", "df", "data"})

    #: Parameter keys that name the real INPUT artifact, in preference order.
    _ENTITY_PARAM_KEYS = ("modality_name", "name", "dataset_id")

    #: Parameter keys that name the real OUTPUT artifact. Analysis tools choose
    #: their own result name (`result_name = f"{modality_name}_pca"`), so the *service* that
    #: emits the IR cannot know it — which is why `output_entities` is the placeholder
    #: `["adata"]` at 45 call sites and an output edge resolved to its own INPUT name. Tools
    #: pass the name they stored under one of these keys; the service layer is untouched.
    _OUTPUT_PARAM_KEYS = ("result_modality_name", "output_modality_name", "result_name")

    #: A step that writes several modalities as one object (deseq2: its input, which
    #: gets the results, and the copy it saves) names them all under this key; the
    #: output placeholder then stands for each of them.
    _OUTPUT_LIST_KEY = "result_modality_names"

    def _resolve_entities(
        self,
        names: Optional[List[str]],
        parameters: Optional[Dict[str, Any]],
        param_keys: Optional[tuple] = None,
    ) -> List[Dict[str, Any]]:
        """Turn IR entity names into activity input/output records.

        Substitutes the real modality name for a code-local placeholder when the parameters
        carry one, and marks the substitution so a consumer can tell a resolved edge from a
        declared one. When nothing better is available the placeholder is kept with
        ``resolved: False`` rather than dropped — an unresolvable edge is still evidence that
        the step touched *something*, and silently omitting it would make the DAG look
        complete when it is not.
        """
        resolved: List[Dict[str, Any]] = []
        params = parameters or {}
        substitutes: List[str] = []
        for key in param_keys or self._ENTITY_PARAM_KEYS:
            value = params.get(key)
            if isinstance(value, str) and value:
                substitutes = [value]
                break
        many = params.get(self._OUTPUT_LIST_KEY)
        if (
            param_keys is self._OUTPUT_PARAM_KEYS
            and isinstance(many, list)
            and many
            and all(isinstance(value, str) and value for value in many)
        ):
            substitutes = list(many)

        for name in names or []:
            text = str(name)
            if text in self._PLACEHOLDER_ENTITIES and substitutes:
                resolved.extend(
                    {"name": value, "resolved": True, "ir_name": text}
                    for value in substitutes
                )
            elif text in self._PLACEHOLDER_ENTITIES:
                resolved.append({"name": text, "resolved": False})
            else:
                resolved.append({"name": text, "resolved": True})
        return resolved

    def create_activity(
        self,
        activity_type: str,
        agent: str,
        inputs: Optional[List[Dict[str, Any]]] = None,
        outputs: Optional[List[Dict[str, Any]]] = None,
        parameters: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
        ir: Optional["AnalysisStep"] = None,
        stored_modalities: Optional[List[Dict[str, Any]]] = None,
        saved_during_step: Optional[bool] = None,
    ) -> str:
        """
        Create a new provenance activity record.

        Args:
            activity_type: Type of activity (e.g., 'data_loading', 'normalization')
            agent: Agent performing the activity (e.g., 'TranscriptomicsAdapter')
            inputs: List of input entities
            outputs: List of output entities
            parameters: Parameters used in the activity
            description: Human-readable description
            ir: Optional AnalysisStep Intermediate Representation for notebook export
            stored_modalities: The modalities (``name``, ``parent``) the session
                stored while the tool ran; recorded only when given
            saved_during_step: For a save, whether the session stored the saved
                modality since the last step was logged, so the save is part of
                the step logged next; recorded only when given

        Returns:
            str: Unique activity ID

        Notes:
            The `ir` parameter enables automatic Jupyter notebook generation.
            Services should emit AnalysisStep objects that contain complete
            information for reproducible code generation without manual mapping.
        """
        activity_id = f"{self.namespace}:activity:{uuid.uuid4()}"
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        # Monotonic sequence number. Timestamps may not uniquely order a session, so `seq`
        # is assigned at append time alongside `self.activities` to remain total and gap-free.
        seq = len(self.activities)

        # Lift the IR's entity lists into the activity's own inputs/outputs.
        # The DAG edges were already being recorded — one level down, in `ir.input_entities`
        # / `ir.output_entities` — while the top-level fields a consumer would read stayed
        # `[]` on every record. Explicit arguments still win, so a caller that knows better
        # than the IR is never overridden.
        if ir is not None:
            if inputs is None:
                inputs = self._resolve_entities(
                    getattr(ir, "input_entities", None), parameters
                )
            if outputs is None:
                outputs = self._resolve_entities(
                    getattr(ir, "output_entities", None),
                    parameters,
                    param_keys=self._OUTPUT_PARAM_KEYS,
                )

        activity = {
            "id": activity_id,
            "seq": seq,
            "type": activity_type,
            "agent": agent,
            "timestamp": timestamp,
            "inputs": inputs or [],
            "outputs": outputs or [],
            "parameters": sanitize_value(parameters or {}),
            "description": description,
            "software_versions": self._get_software_versions(),
        }
        if stored_modalities:
            activity["stored_modalities"] = [dict(entry) for entry in stored_modalities]
        if saved_during_step is not None:
            activity["saved_during_step"] = bool(saved_during_step)

        # Store IR if provided (serialize to dict for JSON compatibility)
        if ir is not None:
            activity["ir"] = ir.to_dict()
            self.logger.debug(f"Stored IR for operation: {ir.operation}")
        else:
            activity["ir"] = None

        self.activities.append(activity)
        self._persist_activity(activity)
        self.logger.debug(f"Created activity: {activity_id} ({activity_type})")

        return activity_id

    def create_entity(
        self,
        entity_type: str,
        uri: Union[str, Path] = None,
        checksum: Optional[str] = None,
        format: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Create a new provenance entity record.

        Args:
            entity_type: Type of entity (e.g., 'dataset', 'plot', 'result')
            uri: URI or path to the entity
            checksum: Optional checksum for integrity verification
            format: File format or data type
            metadata: Additional metadata

        Returns:
            str: Unique entity ID
        """
        entity_id = f"{self.namespace}:entity:{uuid.uuid4()}"

        # Calculate checksum if not provided and entity is a file
        if checksum is None and isinstance(uri, (str, Path)):
            checksum = self._calculate_checksum(uri)

        entity = {
            "id": entity_id,
            "type": entity_type,
            "uri": str(uri) if uri else None,
            "checksum": checksum,
            "format": format,
            "metadata": metadata or {},
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

        self.entities[entity_id] = entity
        self.logger.debug(f"Created entity: {entity_id} ({entity_type})")

        return entity_id

    def create_agent(
        self,
        name: str,
        agent_type: str = "software",
        version: Optional[str] = None,
        description: Optional[str] = None,
    ) -> str:
        """
        Create a new provenance agent record.

        Args:
            name: Name of the agent
            agent_type: Type of agent ('software', 'person', 'organization')
            version: Version of the agent
            description: Description of the agent

        Returns:
            str: Unique agent ID
        """
        agent_id = f"{self.namespace}:agent:{name.replace(' ', '_').lower()}"

        if agent_id not in self.agents:
            agent = {
                "id": agent_id,
                "name": name,
                "type": agent_type,
                "version": version,
                "description": description,
            }
            self.agents[agent_id] = agent
            self.logger.debug(f"Created agent: {agent_id}")

        return agent_id

    def log_data_loading(
        self,
        source_path: Union[str, Path],
        output_entity_id: str,
        adapter_name: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Log a data loading activity.

        Retained for external callers; the catalog does not use it.

        Args:
            source_path: Path to source data file
            output_entity_id: ID of the loaded data entity
            adapter_name: Name of the adapter used
            parameters: Loading parameters

        Returns:
            str: Activity ID
        """
        # Create input entity for source file
        input_entity_id = self.create_entity(
            entity_type="source_file",
            uri=source_path,
            format=self._detect_format(source_path),
        )

        # Create agent for adapter
        agent_id = self.create_agent(
            name=adapter_name,
            agent_type="software",
            description="Data adapter for loading biological data",
        )

        # Create loading activity
        activity_id = self.create_activity(
            activity_type="data_loading",
            agent=agent_id,
            inputs=[{"entity": input_entity_id, "role": "source"}],
            outputs=[{"entity": output_entity_id, "role": "loaded_data"}],
            parameters=parameters,
            description=f"Loaded data from {source_path} using {adapter_name}",
        )

        return activity_id

    def log_data_processing(
        self,
        input_entity_id: str,
        output_entity_id: str,
        processing_type: str,
        agent_name: str,
        parameters: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
    ) -> str:
        """
        Log a data processing activity.

        Retained for external callers; the catalog does not use it.

        Args:
            input_entity_id: ID of input data entity
            output_entity_id: ID of output data entity
            processing_type: Type of processing (e.g., 'normalization', 'filtering')
            agent_name: Name of the processing agent
            parameters: Processing parameters
            description: Description of the processing step

        Returns:
            str: Activity ID
        """
        # Create agent
        agent_id = self.create_agent(
            name=agent_name, agent_type="software", description="Data processing agent"
        )

        # Create processing activity
        activity_id = self.create_activity(
            activity_type=processing_type,
            agent=agent_id,
            inputs=[{"entity": input_entity_id, "role": "input_data"}],
            outputs=[{"entity": output_entity_id, "role": "processed_data"}],
            parameters=parameters,
            description=description or f"Applied {processing_type} to data",
        )

        return activity_id

    def log_data_saving(
        self,
        input_entity_id: str,
        output_path: Union[str, Path],
        backend_name: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Log a data saving activity.

        Retained for external callers; the catalog does not use it.

        Args:
            input_entity_id: ID of input data entity
            output_path: Path where data was saved
            backend_name: Name of the storage backend
            parameters: Saving parameters

        Returns:
            str: Activity ID
        """
        # Create output entity for saved file
        output_entity_id = self.create_entity(
            entity_type="saved_file",
            uri=output_path,
            format=self._detect_format(output_path),
        )

        # Create agent for backend
        agent_id = self.create_agent(
            name=backend_name,
            agent_type="software",
            description="Data storage backend",
        )

        # Create saving activity
        activity_id = self.create_activity(
            activity_type="data_saving",
            agent=agent_id,
            inputs=[{"entity": input_entity_id, "role": "data_to_save"}],
            outputs=[{"entity": output_entity_id, "role": "saved_file"}],
            parameters=parameters,
            description=f"Saved data to {output_path} using {backend_name}",
        )

        return activity_id

    def add_to_anndata(self, adata: anndata.AnnData) -> anndata.AnnData:
        """
        Add provenance information to AnnData object.

        Args:
            adata: AnnData object to annotate

        Returns:
            anndata.AnnData: AnnData with provenance information
        """
        record = provenance_uns(adata)
        record["activities"] = self.activities.copy()
        record["entities"] = self.entities.copy()
        record["agents"] = self.agents.copy()
        record["tracker_namespace"] = self.namespace

        return adata

    def extract_from_anndata(self, adata: anndata.AnnData) -> bool:
        """
        Extract provenance information from AnnData object.

        Args:
            adata: AnnData object containing provenance

        Returns:
            bool: True if provenance was found and extracted
        """
        if "provenance" not in adata.uns:
            return False

        prov_data = adata.uns["provenance"]
        if not isinstance(prov_data, dict):
            return False  # an earlier version's adapter records, no tracker data

        if "activities" in prov_data:
            self.activities.extend(prov_data["activities"])

        if "entities" in prov_data:
            self.entities.update(prov_data["entities"])

        if "agents" in prov_data:
            self.agents.update(prov_data["agents"])

        return True

    def get_lineage(self, entity_id: str) -> List[Dict[str, Any]]:
        """
        Get the complete lineage of an entity.

        Args:
            entity_id: ID of the entity to trace

        Returns:
            List[Dict[str, Any]]: List of activities in the lineage
        """
        lineage = []

        # Find activities that produced this entity
        for activity in self.activities:
            for output in activity.get("outputs", []):
                if output.get("entity") == entity_id:
                    lineage.append(activity)
                    # Recursively find activities that produced the inputs
                    for input_ref in activity.get("inputs", []):
                        input_entity_id = input_ref.get("entity")
                        if input_entity_id:
                            parent_lineage = self.get_lineage(input_entity_id)
                            lineage.extend(parent_lineage)
                    break

        return lineage

    def get_all_activities(self) -> List[Dict[str, Any]]:
        """
        Get all provenance activities recorded in this tracker.

        This method provides direct access to the complete list of activities
        for inspection, analysis, or export. It's particularly useful for
        system tests, debugging, and provenance auditing.

        Returns:
            List[Dict[str, Any]]: List of all activity records, each containing:
                - id: Unique activity identifier
                - type: Activity type (e.g., 'data_loading', 'normalization')
                - agent: Agent that performed the activity
                - timestamp: ISO format timestamp
                - inputs: List of input entities
                - outputs: List of output entities
                - parameters: Parameters used
                - description: Human-readable description
                - ir: Intermediate representation (if available)

        Example:
            >>> tracker = ProvenanceTracker()
            >>> # ... perform some operations ...
            >>> activities = tracker.get_all_activities()
            >>> print(f"Recorded {len(activities)} activities")
            Recorded 5 activities
        """
        return self.activities

    def to_dict(self) -> Dict[str, Any]:
        """
        Export provenance data as dictionary.

        Returns:
            Dict[str, Any]: Complete provenance data
        """
        return {
            "namespace": self.namespace,
            "activities": self.activities,
            "entities": self.entities,
            "agents": self.agents,
            "export_timestamp": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),
        }

    def export_to_json(self, path: str) -> str:
        """
        Export provenance data to a JSON file.

        Convenience wrapper around to_dict() that writes the provenance
        data directly to a file on disk.

        Args:
            path: File path to write JSON output to

        Returns:
            str: The path written to

        Example:
            >>> tracker.export_to_json("/tmp/provenance.json")
            '/tmp/provenance.json'
        """
        data = self.to_dict()
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        return str(file_path)

    def from_dict(self, data: Dict[str, Any]) -> None:
        """
        Import provenance data from dictionary.

        Args:
            data: Provenance data dictionary
        """
        self.namespace = data.get("namespace", self.namespace)
        self.activities = data.get("activities", [])
        self.entities = data.get("entities", {})
        self.agents = data.get("agents", {})

    def _calculate_checksum(self, path: Union[str, Path]) -> Optional[str]:
        """Calculate SHA256 checksum of a file."""
        try:
            path = Path(path)
            if not path.exists():
                return None

            sha256_hash = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)

            return sha256_hash.hexdigest()
        except Exception as e:
            self.logger.warning(f"Failed to calculate checksum for {path}: {e}")
            return None

    def _detect_format(self, path: Union[str, Path]) -> str:
        """Detect file format from extension."""
        path = Path(path)
        extension = path.suffix.lower()

        format_mapping = {
            ".h5ad": "h5ad",
            ".h5": "h5",
            ".csv": "csv",
            ".tsv": "tsv",
            ".txt": "txt",
            ".xlsx": "excel",
            ".xls": "excel",
            ".h5mu": "h5mu",
            ".png": "png",
            ".pdf": "pdf",
            ".svg": "svg",
        }

        return format_mapping.get(extension, "unknown")

    def _get_software_versions(self) -> Dict[str, str]:
        """Get versions of key software packages.

        Results are cached for the lifetime of the tracker instance since
        package versions do not change during a session. This avoids
        repeated importlib.metadata lookups which are expensive at scale
        (e.g., 10K+ activity creations).
        """
        if self._software_versions_cache is not None:
            return self._software_versions_cache

        from importlib.metadata import PackageNotFoundError, version

        versions = {}

        try:
            versions["scanpy"] = version("scanpy")
        except PackageNotFoundError:
            pass

        try:
            versions["anndata"] = version("anndata")
        except PackageNotFoundError:
            pass

        try:
            versions["pandas"] = version("pandas")
        except PackageNotFoundError:
            pass

        try:
            versions["numpy"] = version("numpy")
        except PackageNotFoundError:
            pass

        try:
            versions["lobster"] = version("lobster-ai")
        except PackageNotFoundError:
            # Fallback for development installs
            from lobster.version import __version__

            versions["lobster"] = __version__

        self._software_versions_cache = versions
        return versions
