"""rudder — external learning for frozen LLM decoders.

Layers:
  rudder.backends  - the steer+score engine contract (engine adapters)
  rudder.core      - the substrate: Insight artifacts, store, graph, pool
  rudder.learners  - methodology plugins that produce insights

One primitive everywhere: residual steering (h_L += v); weights are never
modified. See LICENSE (MIT) and server/PROTOCOL.md.
"""

__version__ = "0.2.0"
