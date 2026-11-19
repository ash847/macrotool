"""V2 engine facade: typed access to the existing pricing, scenario and sizing engines.

Everything numerical comes from the shared engine (``analytics``, ``pricing``,
``knowledge_engine``). This package only resolves typed inputs, runs those
engines under a pinned config bundle, and maps their output to V2 contracts.
"""
