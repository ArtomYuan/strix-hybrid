"""Engine package: standalone scheduling engine over a replaceable compute backend.

E0/E1 live here: `loader` (GGUF + GSQ-RCO byte accounting) and
`core.placement` (VRAM/RAM/SSD decisions). `parallel` (TP/EP) and `backend`
(ggml adapter) land in E3/E4 per ROADMAP.md.
"""
__all__ = ["loader", "core"]
VERSION = "0.1-e0"
