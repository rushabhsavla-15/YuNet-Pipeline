FROM nvcr.io/nvidia/tensorrt:25.01-py3

WORKDIR /workspace

CMD ["trtexec", "--onnx=/workspace/weights/face_detection_yunet_2026may_dynamic_batch.onnx", "--saveEngine=/workspace/weights/face_detection_yunet_2026may_dynamic_batch.engine", "--minShapes=input:1x3x640x640", "--optShapes=input:4x3x640x640", "--maxShapes=input:8x3x640x640", "--fp16"]
