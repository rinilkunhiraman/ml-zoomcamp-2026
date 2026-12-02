
import onnxruntime as ort

session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"],
)

print("INPUTS:")
for input_node in session.get_inputs():
    print("Name:", input_node.name)
    print("Shape:", input_node.shape)
    print("Type:", input_node.type)

print("\nOUTPUTS:")
for output_node in session.get_outputs():
    print("Name:", output_node.name)
    print("Shape:", output_node.shape)
    print("Type:", output_node.type)
