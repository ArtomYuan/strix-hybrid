# XRT-free NPU runtime — source map and init sequence

Status: **probe only**. `GET_INFO` and `CREATE_BO` work without XRT; `CREATE_HWCTX` still fails at firmware `Map host buffer` (`status 0x4000003`).

## Official sources

| Source | Path |
|:--|:--|
| Kernel driver | `torvalds/linux` → `drivers/accel/amdxdna` |
| AMD XDNA driver + XRT SHIM | `amd/xdna-driver` |
| XRT core | `Xilinx/XRT` |

The SHIM is the reference implementation for the NPU ioctl sequence:

```text
amd/xdna-driver/src/shim/hwctx.cpp
amd/xdna-driver/src/shim/kmq/hwctx.cpp
amd/xdna-driver/src/shim/kmq/pcidev.cpp
amd/xdna-driver/src/shim/buffer.cpp
amd/xdna-driver/src/shim/device.cpp
```

## KMQ init sequence (from the SHIM)

### 1. First open: device heap

`src/shim/kmq/pcidev.cpp`:

```cpp
constexpr size_t heap_page_size = 64ul * 1024 * 1024;
const size_t max_heap_sz = 512UL << 20;
auto heap_sz = std::min(heap_page_size * get_heap_num_pages(), max_heap_sz);

m_dev_heap_bo = std::make_unique<buffer>(
    *this, heap_sz, max_heap_sz, AMDXDNA_BO_DEV_HEAP, heap_page_size);
```

- type: `AMDXDNA_BO_DEV_HEAP`
- initial size: 64 MiB
- max size: 512 MiB
- alignment: 64 MiB

### 2. Create hwctx

`src/shim/hwctx.cpp`:

```cpp
create_ctx_arg arg = {
  .qos = qos,
  .umq_bo = q_bo,           // KMQ: AMDXDNA_INVALID_BO_HANDLE
  .log_buf_bo = { AMDXDNA_INVALID_BO_HANDLE, AMDXDNA_INVALID_BO_HANDLE },
  .max_opc = max_opc,
  .num_tiles = n_cols * m_device.get_core_rows()
};
```

`src/shim/kmq/hwq.cpp`:

```cpp
bo_id hwq_kmq::get_queue_bo() const {
  return { AMDXDNA_INVALID_BO_HANDLE, AMDXDNA_INVALID_BO_HANDLE };
}
```

- `umq_bo` and `log_buf_bo`: `0xFFFFFFFF`, not `0`
- `max_opc`: `xclbin` partition `ops_per_cycle`
- `num_tiles`: `n_cols * core_rows`
- QoS: `user_start_col = 0xFF` (`USER_START_COL_NOT_REQUESTED`)

The system header on B is older than the SHIM header:

- system `amdxdna_qos_info`: 24 bytes, no `user_start_col`
- SHIM `amdxdna_qos_info`: 32 bytes, includes `user_start_col`, `reserved`

Compile against `amd/xdna-driver/include/uapi/drm/amdxdna_accel.h`, not only `/usr/include/drm/amdxdna_accel.h`.

### 3. Configure CU with PDI

`src/shim/kmq/hwctx.cpp`:

```cpp
for each CU:
  pdi = xp.get_cu_pdi(i)
  bo = alloc_bo(pdi.size(), XRT_BO_FLAGS_CACHEABLE)
  memcpy(bo->vaddr(), pdi.data(), pdi.size())
  bo->sync(host2device, bo->size(), 0)
  cf.cu_bo = bo->id().handle
  cf.cu_func = xp.get_cu_func(i)

config_ctx_cu_config_arg arg = {
  .ctx_handle = get_slotidx(),
  .conf_buf = cu_conf_param_buf,
};
```

### 4. BO mapping

`buffer.cpp` and `kmq/pcidev.cpp`:

- `CREATE_BO` with type
- `GET_BO_INFO` for `map_offset` / `xdna_addr`
- `mmap` the map offset for host access
- `SYNC_BO` for cache maintenance
- device BO allocation may expand the heap in 64 MiB chunks

## Direct ioctl probes

| File | Result |
|:--|:--|
| `bench/npu/drm_info_probe.cpp` | `GET_INFO` returns firmware `1.1.2 build 65` |
| `bench/npu/npu_drm_probe.cpp` | heap BO OK; `CREATE_HWCTX` fails in `aie2_map_host_buf` |
| `bench/npu/ioctl_dump.c` | captures XRT's real `CREATE_BO` / `CREATE_HWCTX` / `CONFIG_HWCTX` args |

## Current failure

`dmesg`:

```text
aie_send_mgmt_msg_wait: command opcode 0x106 failed, status 0x4000003
aie2_hwctx_init: Map host buffer failed, ret -22
amdxdna_drm_create_hwctx_ioctl: Init hwctx failed, ret -22
```

Opcode `0x106` is `MSG_OP_MAP_HOST_BUFFER`; the firmware rejects the heap mapping. Known differences still under investigation:

1. heap must be the first-open 64 MiB `/ 512 MiB` expandable object, not a bare `CREATE_BO`;
2. QoS must be the 32-byte SHIM layout with `user_start_col = 0xFF`;
3. `umq_bo` / `log_buf_bo` must be `0xFFFFFFFF`;
4. `num_tiles = n_cols * core_rows`;
5. heap address alignment is 64 MiB.

The first three are now implemented; the failure persists, so the remaining gap is in heap lifecycle or firmware mapping requirements.

## Implementation checklist

- [x] open `/dev/accel/accel0`
- [x] `GET_INFO` firmware query
- [x] `CREATE_BO` heap
- [x] `GET_BO_INFO` / mmap
- [x] 32-byte QoS layout
- [x] `umq_bo` / `log_buf_bo` invalid handle
- [ ] `CREATE_HWCTX` passes firmware mapping
- [ ] PDI BO + `CONFIG_HWCTX`
- [ ] `EXEC_CMD` with control packet
- [ ] completion / timeout / reset
