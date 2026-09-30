from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "weights" / "face_detection_yunet_2026may.onnx"
OUTPUT = ROOT / "weights" / "face_detection_yunet_2026may_dynamic_batch.onnx"


def get_value(model, name):
    # Initializer
    for init in model.graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)

    # Constant node
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        if not node.output or node.output[0] != name:
            continue

        for attr in node.attribute:
            if attr.name == "value":
                return numpy_helper.to_array(attr.t)

    return None


def set_value(model, name, values):
    values = np.asarray(values, dtype=np.int64)

    # Initializer
    for init in model.graph.initializer:
        if init.name == name:
            init.CopyFrom(numpy_helper.from_array(values, name))
            return "initializer"

    # Constant node
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        if not node.output or node.output[0] != name:
            continue

        for attr in node.attribute:
            if attr.name == "value":
                attr.t.CopyFrom(numpy_helper.from_array(values))
                return "constant"

    raise RuntimeError(f"Could not find shape tensor: {name}")


def make_dynamic_output(output, channels):
    dims = output.type.tensor_type.shape.dim

    # [batch, number_of_predictions, channels]
    while len(dims) < 3:
        dims.add()

    dims[0].ClearField("dim_value")
    dims[0].dim_param = "batch"

    dims[1].ClearField("dim_value")
    dims[1].dim_param = "dim"

    dims[2].ClearField("dim_value")
    dims[2].dim_param = ""
    dims[2].dim_value = channels


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Model not found: {INPUT}")

    print("=== Loading model ===")
    print("Input :", INPUT)
    print("Output:", OUTPUT)

    model = onnx.load(str(INPUT))

    producers = {}
    for node in model.graph.node:
        for name in node.output:
            producers[name] = node

    # The 12 outputs are controlled by only 3 shared shape tensors:
    #   290 -> [1, -1, 1]   for cls/objectness
    #   362 -> [1, -1, 4]   for bbox
    #   395 -> [1, -1, 10]  for landmarks
    #
    # Patch each shared tensor exactly once.
    shape_names = {}
    expected_channels = {}

    print("\n=== Finding shared reshape tensors ===")

    for output in model.graph.output:
        node = producers.get(output.name)

        if node is None:
            raise RuntimeError(f"No producer found for output {output.name}")

        # Walk backward until Reshape.
        current = node
        seen = set()

        while current is not None and current.name not in seen:
            seen.add(current.name)

            if current.op_type == "Reshape" and len(current.input) >= 2:
                shape_name = current.input[1]
                shape = get_value(model, shape_name)

                if shape is not None:
                    shape = shape.reshape(-1).astype(np.int64).tolist()

                    if len(shape) == 3 and shape[0] == 1 and shape[1] == -1:
                        shape_names[shape_name] = shape
                        expected_channels[output.name] = int(shape[2])
                        break

            if not current.input:
                break

            current = producers.get(current.input[0])

        else:
            current = None

        if output.name not in expected_channels:
            raise RuntimeError(
                f"Could not find [1,-1,C] Reshape for output {output.name}"
            )

    print("Shared shape tensors found:")

    for name, old in shape_names.items():
        new = [0, old[1], old[2]]
        print(f"  {name}: {old} -> {new}")
        set_value(model, name, new)

    # Make every graph output explicitly dynamic in dimensions 0 and 1.
    print("\n=== Updating output metadata ===")

    for output in model.graph.output:
        channels = expected_channels[output.name]
        make_dynamic_output(output, channels)

        dims = output.type.tensor_type.shape.dim
        shape = [
            d.dim_param if d.dim_param else d.dim_value
            for d in dims
        ]

        print(f"  {output.name}: {shape}")

    # Make input batch dynamic too.
    input_info = model.graph.input[0]
    input_dims = input_info.type.tensor_type.shape.dim

    input_dims[0].ClearField("dim_value")
    input_dims[0].dim_param = "batch"

    print("\nInput:", [
        d.dim_param if d.dim_param else d.dim_value
        for d in input_dims
    ])

    onnx.checker.check_model(model)
    onnx.save(model, str(OUTPUT))

    print("\nSaved:", OUTPUT)

    print("\n=== CUDA validation ===")

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(directory="")
        except Exception as exc:
            print("DLL preload warning:", exc)

    print("ORT:", ort.__version__)
    available = ort.get_available_providers()
    print("Available providers:", available)

    if "CUDAExecutionProvider" not in available:
        raise RuntimeError("CUDAExecutionProvider is not available.")

    session = ort.InferenceSession(
        str(OUTPUT),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    print("Session providers:", session.get_providers())

    inp = session.get_inputs()[0]
    print("Runtime input:", inp.name, inp.shape, inp.type)

    expected_n = [6400, 1600, 400]

    for batch in (1, 2, 4):
        print(f"\nRunning CUDA test: batch={batch}")

        sample = np.random.rand(
            batch, 3, 640, 640
        ).astype(np.float32)

        outputs = session.run(
            None,
            {inp.name: sample},
        )

        shapes = [tuple(x.shape) for x in outputs]
        print("Output shapes:", shapes)

        for i, value in enumerate(outputs):
            level = i % 3

            if i < 6:
                channels = 1
            elif i < 9:
                channels = 4
            else:
                channels = 10

            expected = (
                batch,
                expected_n[level],
                channels,
            )

            if tuple(value.shape) != expected:
                raise RuntimeError(
                    f"Output {i} shape {tuple(value.shape)} "
                    f"!= expected {expected}"
                )

    print("\n" + "=" * 60)
    print("SUCCESS")
    print("True dynamic batch works on CUDA.")
    print("Validated batch=1, batch=2 and batch=4.")
    print("Output model:")
    print(OUTPUT)
    print("=" * 60)


if __name__ == "__main__":
    main()
