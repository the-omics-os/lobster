"""Compatibility exports for pharmacogenomics in the drug discovery parent."""

from lobster.agents.drug_discovery.drug_discovery_expert import (
    AGENT_CONFIG as AGENT_CONFIG,
)
from lobster.agents.drug_discovery.drug_discovery_expert import (
    drug_discovery_expert,
)
from lobster.agents.drug_discovery.pharmacogenomics_tools import (
    create_pharmacogenomics_tools as create_pharmacogenomics_tools,
)
from lobster.agents.drug_discovery.prompts import (
    create_pharmacogenomics_expert_prompt as create_pharmacogenomics_expert_prompt,
)
from lobster.agents.drug_discovery.state import (
    PharmacogenomicsExpertState as PharmacogenomicsExpertState,
)

pharmacogenomics_expert = drug_discovery_expert
config = AGENT_CONFIG
