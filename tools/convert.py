# /// script
# requires-python = "==3.12.*"
# dependencies = ["onnx2tf[tensorflow]==2.6.9", "remotezip"]
# ///
"""Convert DepthART MobileNetV4-S to a fully int8 .tflite and measure the accuracy loss.

Run from the repository root:

    uv sync --script tools/convert.py
    $(uv python find --script tools/convert.py) -I tools/convert.py

Everything goes to models/, which git ignores. The weights have license restrictions: see
https://github.com/xuefeng-cvr/DepthART#%EF%B8%8F-license-and-third-party-notices
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"
ONNX_URL = "https://huggingface.co/Fengxue93/DepthART/resolve/main/onnx/relative_mnv4s_224_default.onnx"
PHOTOS_URL = "http://images.cocodataset.org/zips/val2017.zip"
ONNX = MODELS / "onnx" / "depthart_mnv4s_224.onnx"
PHOTOS = MODELS / "photos"
SAVED_MODEL = MODELS / "saved_model"
TFLITE = MODELS / "depthart_mnv4s_224_int8.tflite"
PREVIEWS = MODELS / "previews"
GOLDEN_FRAME = MODELS / "golden_frame.rgb"
GOLDEN_DEPTH = MODELS / "golden_depth.i8"

SIZE = 224
MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])
CALIBRATION_PHOTOS = 250
EVALUATION_PHOTOS = 50
MIN_CORRELATION = 0.97


def download():
    """Fetch the ONNX graph and an evenly spaced subset of the COCO validation photos."""
    from remotezip import RemoteZip

    if not ONNX.exists():
        ONNX.parent.mkdir(parents=True, exist_ok=True)
        partial = ONNX.with_suffix(".part")
        urllib.request.urlretrieve(ONNX_URL, partial)
        partial.rename(ONNX)

    count = CALIBRATION_PHOTOS + EVALUATION_PHOTOS
    if len(list(PHOTOS.glob("*.jpg"))) < count:
        PHOTOS.mkdir(parents=True, exist_ok=True)
        with RemoteZip(PHOTOS_URL) as archive:
            names = sorted(n for n in archive.namelist() if n.endswith(".jpg"))
            for name in names[:: len(names) // count][:count]:
                (PHOTOS / Path(name).name).write_bytes(archive.read(name))


def preprocess(path):
    """Return the photo as a normalised NHWC batch, like DepthART's relative/infer_image.py."""
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return ((rgb - MEAN) / STD)[None]


def quantise(photos):
    """Write the int8 model, with activation ranges taken from the calibration photos."""
    import onnx
    import onnx2tf
    import onnxsim
    import tensorflow as tf

    # onnx2tf mixes up the layout of resizes whose size is computed in the graph, so fold them.
    simplified, valid = onnxsim.simplify(onnx.load(ONNX))
    if not valid:
        raise SystemExit("the simplified ONNX graph does not match the original")
    simplified_path = ONNX.with_suffix(".sim.onnx")
    onnx.save(simplified, simplified_path)

    onnx2tf.convert(
        input_onnx_file_path=str(simplified_path),
        output_folder_path=str(SAVED_MODEL),
        tflite_backend="tf_converter",
        output_signaturedefs=True,
        non_verbose=True,
    )
    converter = tf.lite.TFLiteConverter.from_saved_model(str(SAVED_MODEL))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([preprocess(p)] for p in photos)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    TFLITE.write_bytes(converter.convert())


def evaluate(photos):
    """Return the per-photo correlation between the float ONNX and int8 depth maps."""
    import onnxruntime
    from ai_edge_litert.interpreter import Interpreter

    reference = onnxruntime.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    interpreter = Interpreter(str(TFLITE))
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    print("input", inp["shape"], inp["quantization"], "output", out["shape"], out["quantization"])
    print("operators", sorted({op["op_name"] for op in interpreter._get_ops_details()}))

    PREVIEWS.mkdir(exist_ok=True)
    correlations = []
    for index, path in enumerate(photos):
        image = preprocess(path)
        expected = reference.run(None, {"image": image.transpose(0, 3, 1, 2)})[0].squeeze()
        scale, zero = inp["quantization"]
        quantised = np.clip(np.round(image / scale + zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], quantised)
        interpreter.invoke()
        actual = interpreter.get_tensor(out["index"]).squeeze().astype(np.float32)
        correlations.append(np.corrcoef(expected.ravel(), actual.ravel())[0, 1])
        if index < 6:
            save_preview(path, expected, actual)
    return np.array(correlations)


def save_golden(path):
    """Save one 224x224 RGB frame and its int8 depth map from the TFLite reference kernels."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    frame = cv2.resize(cv2.imread(str(path)), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    interpreter = Interpreter(str(TFLITE), experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    scale, zero = inp["quantization"]
    image = (frame.astype(np.float32) / 255 - MEAN) / STD
    interpreter.set_tensor(inp["index"], np.clip(np.round(image / scale + zero), -128, 127).astype(np.int8)[None])
    interpreter.invoke()
    GOLDEN_FRAME.write_bytes(frame.tobytes())
    GOLDEN_DEPTH.write_bytes(interpreter.get_tensor(out["index"]).tobytes())


def save_preview(path, expected, actual):
    """Save photo, float depth and int8 depth side by side. Brighter means a larger value."""
    gray = [cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) for d in (expected, actual)]
    photo = cv2.resize(cv2.imread(str(path)), (SIZE, SIZE))
    panels = [photo] + [cv2.applyColorMap(g, cv2.COLORMAP_INFERNO) for g in gray]
    cv2.imwrite(str(PREVIEWS / f"{path.stem}.png"), np.hstack(panels))


def main():
    """Download, convert and evaluate; exit with an error if int8 loses too much accuracy."""
    download()
    photos = sorted(PHOTOS.glob("*.jpg"))
    evaluation = photos[:: len(photos) // EVALUATION_PHOTOS][:EVALUATION_PHOTOS]
    quantise([p for p in photos if p not in evaluation])
    result = evaluate(evaluation)
    save_golden(evaluation[1])
    print(f"{TFLITE.name}: {TFLITE.stat().st_size} bytes")
    print(f"correlation mean {result.mean():.4f} min {result.min():.4f}")
    if result.mean() < MIN_CORRELATION:
        raise SystemExit(f"int8 correlation is below {MIN_CORRELATION}")


if __name__ == "__main__":
    main()
