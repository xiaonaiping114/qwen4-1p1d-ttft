"""Check the Wave 6 HTTP library before starting the backends."""
import base64
import ctypes as ct
import struct
import sys


def check_tokens(lib):
    decode = lib.rsi_b64_decode_u32_validate
    decode.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_uint32, ct.POINTER(ct.c_uint32),
                       ct.c_size_t, ct.POINTER(ct.c_size_t)]
    decode.restype = ct.c_int
    out = (ct.c_uint32 * 3)()
    count = ct.c_size_t()
    for ids in [(17,), (17, 23), (17, 23, 391)]:
        raw = struct.pack(f"<{len(ids)}I", *ids)
        data = base64.b64encode(raw)
        if (decode(data, len(data), 392, out, len(out), ct.byref(count)) != 0
                or count.value != len(ids) or tuple(out[:count.value]) != ids):
            raise RuntimeError("Incorrect token ID decoding")
        if decode(data, len(data), max(ids), out, len(out), ct.byref(count)) == 0:
            raise RuntimeError("Out-of-vocabulary token accepted")


if __name__ == "__main__":
    library = ct.CDLL(sys.argv[1])
    check_tokens(library)
    if not library.rsi_http_has_cpp_jpeg_decode():
        sys.exit("Wave 6 requires libjpeg.so.62 or compatible Pillow libjpeg in IMAGE")
    print("Wave 6 token validation and JPEG symbol lookup passed")
