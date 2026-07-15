# Utils Submodule

`utils/` currently contains the TensorRT/PyCUDA wrapper used by the vision model adapters.

## Configuration

The wrapper accepts engine paths and tensor settings from callers. `vision_worker.py` now obtains those values from `models.vision` and `vision_inference` in `config.json`; the wrapper does not load the central config itself.

## Files

| File | Responsibility |
| --- | --- |
| `trt_wrapper.py` | Deserializes TensorRT engines, allocates reusable pinned host/device buffers, supports dynamic input shapes, and runs async CUDA inference. |

## Runtime Behavior

`TRTModel(engine_path)`:

1. Creates a TensorRT logger and runtime.
2. Reads a serialized engine from `engine_path`.
3. Deserializes the CUDA engine and creates an execution context.
4. Creates a CUDA stream.
5. Enumerates input/output tensors.
6. Allocates pinned host memory and device memory for each binding.
7. Reuses and grows buffers as needed for supported dynamic shapes.

Main methods:

| Method | Behavior |
| --- | --- |
| `supports_input_shape(name, shape)` | Checks that `shape` matches static dimensions and, when available, TensorRT profile min/max ranges. |
| `input_array(name, shape)` | Returns a shaped view into reusable pinned host input memory. Useful to avoid per-frame allocations. |
| `infer(input_name, input_array)` | Copies input to device, executes `execute_async_v3`, copies outputs back, synchronizes the stream, and returns output arrays by tensor name. |

The wrapper imports `pycuda.autoinit`, which creates a CUDA context as an import side effect.

## Command-Line Arguments

None. `utils/` exposes no CLI.

## Endpoints

None.

## Emitted Events

None.

## Subscribed Events

None.

## Used By

| Caller | Behavior |
| --- | --- |
| `vision.vision_models.RetinaFaceTRT` | Face detection inference. |
| `vision.vision_models.ArcFaceTRT` | Face embedding inference. |
| `vision.vision_models.MobileGazeTRT` | Gaze inference. |

## Dependencies

| Dependency | Requirement |
| --- | --- |
| `tensorrt` | Must match the serialized engine and JetPack/TensorRT runtime. |
| `pycuda` | Must match the installed CUDA runtime. |
| `numpy` | Used for pinned host array views and output copies. |

## Failure Modes

| Failure | Raised error |
| --- | --- |
| Engine cannot be deserialized | `RuntimeError("failed to deserialize TensorRT engine: ...")`. |
| Execution context cannot be created | `RuntimeError("failed to create TensorRT execution context")`. |
| Input tensor name unknown | `KeyError`. |
| Requested input shape unsupported | `ValueError`. |
| TensorRT shape inference incomplete | `RuntimeError`. |
| `execute_async_v3` returns false | `RuntimeError("TensorRT execution failed")`. |
