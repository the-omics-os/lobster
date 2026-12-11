"""Compatibility exports for clinical development in the drug discovery parent."""

from lobster.agents.drug_discovery.clinical_tools import (
    create_clinical_tools as create_clinical_tools,
)
from lobster.agents.drug_discovery.drug_discovery_expert import (
    AGENT_CONFIG as AGENT_CONFIG,
)
from lobster.agents.drug_discovery.drug_discovery_expert import (
    drug_discovery_expert,
)
from lobster.agents.drug_discovery.prompts import (
    create_clinical_dev_expert_prompt as create_clinical_dev_expert_prompt,
)
from lobster.agents.drug_discovery.state import (
    ClinicalDevExpertState as ClinicalDevExpertState,
)

clinical_dev_expert = drug_discovery_expert
config = AGENT_CONFIG
