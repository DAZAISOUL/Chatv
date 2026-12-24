"""يحوّل ContentVec/GA/GB إلى نسخ ثابتة الشكل بدقة fp16 لتجربتها على Hexagon NPU."""
import sys, numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto
from onnxruntime.tools import onnx_model_utils as U
from onnxconverter_common import float16

WIN_SAMPLES_16K = 8400   # 50 إطار × 160 + 400 حشو
GA_T = 50
GB_N = 42                # CHUNK_FRAMES(34) + 2*GB_EDGE(4)

def fix(src, dst, shapes):
    m = onnx.load(src)
    for name, shp in shapes.items():
        U.make_input_shape_fixed(m.graph, name, shp)
    U.fix_output_shapes(m)
    # حذف value_info القديم كي يُعاد استنتاجه بأشكال ثابتة
    del m.graph.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    m16 = float16.convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
    onnx.save(m16, dst)
    print("saved", dst)

def feeds(sess, shapes):
    out = {}
    for i in sess.get_inputs():
        shp = [d if isinstance(d, int) else 1 for d in i.shape]
        if "int64" in i.type: out[i.name] = np.ones(shp, dtype=np.int64)
        else: out[i.name] = (np.random.RandomState(0).randn(*shp) * 0.1).astype(np.float32)
    return out

def compare(a, b, shapes_hint=""):
    sa = ort.InferenceSession(a, providers=["CPUExecutionProvider"])
    sb = ort.InferenceSession(b, providers=["CPUExecutionProvider"])
    fa = feeds(sa, None)
    fb = {k: v for k, v in fa.items() if k in [i.name for i in sb.get_inputs()]}
    for i in sb.get_inputs():
        if i.name in fb and list(fb[i.name].shape) != [d if isinstance(d, int) else 1 for d in i.shape]:
            shp = [d if isinstance(d, int) else 1 for d in i.shape]
            fb[i.name] = np.resize(fb[i.name], shp)
    try:
        ra = sa.run(None, fb)[0].ravel(); rb = sb.run(None, fb)[0].ravel()
        n = min(len(ra), len(rb))
        cos = float(np.dot(ra[:n], rb[:n]) / (np.linalg.norm(ra[:n]) * np.linalg.norm(rb[:n]) + 1e-9))
        print(f"{b}: cosine vs fp32 = {cos:.4f}")
    except Exception as e:
        print(f"{b}: compare skipped: {e}")

jobs = [
    ("contentvec_fp32.onnx" if __import__("os").path.exists("contentvec_fp32.onnx") else "contentvec.onnx", "cv_npu.onnx", {"input_values": [1, WIN_SAMPLES_16K], "attention_mask": [1, WIN_SAMPLES_16K]}),
    ("ga.onnx", "ga_npu.onnx", {"phone": [1, GA_T, 768], "phone_lengths": [1], "pitch": [1, GA_T], "ds": [1]}),
    ("gb.onnx", "gb_npu.onnx", {"z": [1, 192, GB_N], "pitchf": [1, GB_N], "ds": [1]}),
]
ok = 0
for src, dst, shapes in jobs:
    try:
        names = {i.name for i in onnx.load(src, load_external_data=False).graph.input}
        fix(src, dst, {k: v for k, v in shapes.items() if k in names})
        ok += 1
    except Exception as e:
        print("FAILED", dst, repr(e)[:300])
sys.exit(0 if ok else 1)
