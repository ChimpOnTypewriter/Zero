import numpy as np
import tensorrt as trt
import pycuda._driver as cuda
import pycuda.autoinit  # noqa: F401  # creates CUDA context by import side effect


class TRTModel:
    def __init__(self, engine_path: str):
        self.logger = trt.Logger(trt.Logger.WARNING)

        with open(engine_path, "rb") as f:
            engine_bytes = f.read()

        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("failed to create TensorRT execution context")

        self.stream = cuda.Stream()
        self.bindings = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            shape = tuple(self.engine.get_tensor_shape(name))
            self.bindings[name] = {
                "name": name,
                "mode": mode,
                "dtype": dtype,
                "shape": shape,
                "host": None,
                "device": None,
                "capacity": 0,
            }
            initial_shape = tuple(max(1, dim) for dim in shape)
            self._ensure_capacity(name, initial_shape)

    def _ensure_capacity(self, name: str, shape: tuple[int, ...]) -> None:
        if any(dim < 0 for dim in shape):
            raise RuntimeError(f"TensorRT shape for {name} is unresolved: {shape}")
        size = max(1, int(np.prod(shape)))
        binding = self.bindings[name]
        if size <= binding["capacity"]:
            return

        old_device = binding["device"]
        host_mem = cuda.pagelocked_empty(size, binding["dtype"])
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        binding["host"] = host_mem
        binding["device"] = device_mem
        binding["capacity"] = size
        if old_device is not None:
            old_device.free()

    def supports_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
        if name not in self.bindings:
            return False
        declared = self.bindings[name]["shape"]
        if len(declared) != len(shape):
            return False
        if not all(
            expected == -1 or expected == actual
            for expected, actual in zip(declared, shape)
        ):
            return False
        if not any(expected == -1 for expected in declared):
            return True
        get_profile = getattr(self.engine, "get_tensor_profile_shape", None)
        if get_profile is None:
            return True
        try:
            minimum, _, maximum = get_profile(name, 0)
        except Exception:
            return True
        return all(
            int(low) <= int(actual) <= int(high)
            for low, actual, high in zip(minimum, shape, maximum)
        )

    def input_array(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        """Return a shaped view of the reusable pinned host input buffer."""
        if name not in self.bindings:
            raise KeyError(f"unknown TensorRT input: {name}")
        if not self.supports_input_shape(name, shape):
            raise ValueError(f"unsupported TensorRT input shape for {name}: {shape}")
        binding = self.bindings[name]
        if binding["mode"] != trt.TensorIOMode.INPUT:
            raise ValueError(f"TensorRT tensor is not an input: {name}")
        self._ensure_capacity(name, shape)
        size = int(np.prod(shape))
        return binding["host"][:size].reshape(shape)

    def infer(self, input_name: str, input_array: np.ndarray) -> dict[str, np.ndarray]:
        if input_name not in self.bindings:
            raise KeyError(f"unknown TensorRT input: {input_name}")

        binding = self.bindings[input_name]
        input_array = np.ascontiguousarray(input_array, dtype=binding["dtype"])
        declared_shape = binding["shape"]
        if any(dim == -1 for dim in declared_shape):
            if not self.context.set_input_shape(input_name, input_array.shape):
                raise ValueError(
                    f"TensorRT rejected shape {input_array.shape} for {input_name}"
                )
        elif tuple(input_array.shape) != declared_shape:
            raise ValueError(
                f"expected {input_name} shape {declared_shape}, got {input_array.shape}"
            )

        infer_shapes = getattr(self.context, "infer_shapes", None)
        if infer_shapes is not None:
            missing = infer_shapes()
            if missing:
                raise RuntimeError(f"TensorRT shape inference incomplete: {missing}")

        resolved_shapes = {}
        for name in self.bindings:
            shape = tuple(self.context.get_tensor_shape(name))
            self._ensure_capacity(name, shape)
            resolved_shapes[name] = shape
            self.context.set_tensor_address(name, int(self.bindings[name]["device"]))

        input_size = int(np.prod(input_array.shape))
        host_input = binding["host"][:input_size]
        if not np.shares_memory(input_array, host_input):
            np.copyto(host_input, input_array.reshape(-1))
        cuda.memcpy_htod_async(
            binding["device"], host_input, self.stream
        )

        if not self.context.execute_async_v3(stream_handle=self.stream.handle):
            raise RuntimeError("TensorRT execution failed")

        outputs = {}
        for name, output in self.bindings.items():
            if output["mode"] != trt.TensorIOMode.OUTPUT:
                continue
            shape = resolved_shapes[name]
            size = int(np.prod(shape))
            cuda.memcpy_dtoh_async(
                output["host"][:size], output["device"], self.stream
            )
            outputs[name] = output["host"][:size]

        self.stream.synchronize()
        return {
            name: np.array(value, copy=True).reshape(resolved_shapes[name])
            for name, value in outputs.items()
        }
