
import onnxruntime as ort

from preprocessing import download_image, prepare_image, SAMPLE_URL


session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"],
)

image = download_image(SAMPLE_URL)
tensor = prepare_image(image)

output = session.run(
    ["output"],
    {"input": tensor},
)[0]

probability = float(output[0][0])

print("Straight probability:", probability)
print("Rounded probability:", round(probability, 3))
print("Prediction:", "straight" if probability >= 0.5 else "curly")
