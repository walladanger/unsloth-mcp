# One model per GPU (two or three workers)

Use this to run one model on each 3090 (two workers), or one on each 3090 plus a
third on the 4070. Start one controller, then open its existing panel. New installations default
to three instances. If your current config explicitly sets a limit of two,
change max_models under [mcp] to 3 and restart after draining sessions.
Keep the controller on loopback. The panel can start processes.

Each worker owns one card; no model is split across cards. On a PC where the
3090s sit on PCIe x8 and the 4070 on PCIe x1, that matters: give the 4070 a
model that fits in its free memory (about 10 GB, as it also drives the
displays). Loading over x1 is slower, but once loaded it runs from its own VRAM.

1. In "Load models", choose "A separate model on each GPU", then tick the cards to use (the two 3090s by default).
   Choose one NVIDIA device per row. Use the PCI bus label to distinguish
   identical cards. Select a local GGUF per row and context in tokens.
2. Choose Load two (or Load all three). The panel previews weight headroom and asks for
   confirmation. This requires an idle controller. KV and work buffers can
   still exhaust memory. Start with small files at 32768 tokens.
3. The controller starts gpu-a, gpu-b (and gpu-c) sequentially, each with the
   "single" preset (64K default, q8 KV, no MTP or engram offload). The setup is
   saved, and the tray's "Load last one-model-per-GPU setup" starts it again. Check loaded
   models, logs and connection_info for actual ports. Point clients at the
   returned /v1 URLs. A tray tooltip displays requested GPU indices.
4. To call three_gpu_profile via MCP, pass assignments as two or three objects
   each containing uuid from server_status, model from list_local_models
   (absolute path), and context (integer tokens). Preview defaults to true.
   To apply, resend with preview false and allow up to 240 seconds per
   worker plus overhead. Never retry until server_status is reconciled.

Each worker receives its own CUDA_VISIBLE_DEVICES. Use a CUDA backend
that honors this environment variable. Verify physical residency with
GPU process telemetry. Indices displayed by the controller describe
selection only. Shared GPU memory, external jobs and backends that reset
device visibility can invalidate the estimate. No global CUDA changes.

This feature uses the standalone supervisor. The Studio fork's gpu_ids
option is a separate native MCP path. Do not launch duplicate copies of
the same workload through both. No Windows automation service is required.
