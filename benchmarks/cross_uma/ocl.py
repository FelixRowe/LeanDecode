"""Minimal OpenCL 1.2 driver for Windows, no third-party OpenCL package."""

import ctypes as C

P = C.c_void_p
I = C.c_int
U = C.c_uint
S = C.c_size_t
T = C.c_ulonglong
lib = C.WinDLL("OpenCL.dll")


def bind(api, ret, *args):
    f = getattr(lib, "cl" + api)
    f.restype = ret
    f.argtypes = args
    return f


def must(e):
    if e:
        raise RuntimeError("OpenCL error " + str(e))


ref = C.byref
plats = bind("GetPlatformIDs", I, U, P, P)
devs = bind("GetDeviceIDs", I, P, T, U, P, P)
info = bind("GetDeviceInfo", I, P, U, S, P, P)
context = bind("CreateContext", P, P, U, P, P, P, P)
queue = bind("CreateCommandQueue", P, P, P, T, P)
program = bind("CreateProgramWithSource", P, P, U, P, P, P)
build = bind("BuildProgram", I, P, U, P, C.c_char_p, P, P)
blog = bind("GetProgramBuildInfo", I, P, P, U, S, P, P)
kernel = bind("CreateKernel", P, P, C.c_char_p, P)
buffer = bind("CreateBuffer", P, P, T, S, P, P)
arg = bind("SetKernelArg", I, P, U, S, P)
enqueue = bind("EnqueueNDRangeKernel", I, P, P, U, P, P, P, U, P, P)
finish = bind("Finish", I, P)
profile = bind("GetEventProfilingInfo", I, P, U, S, P, P)
release_event = bind("ReleaseEvent", I, P)
release_mem = bind("ReleaseMemObject", I, P)
read = bind("EnqueueReadBuffer", I, P, P, U, S, S, P, U, P, P)


def discover():
    n = U()
    must(plats(0, None, ref(n)))
    pp = (P * n.value)()
    must(plats(n, pp, None))
    for p in pp:
        if devs(p, 4, 0, None, ref(n)):
            continue
        dd = (P * n.value)()
        must(devs(p, 4, n, dd, None))
        for d in dd:

            def field(code, ty=None, device=d):
                b = C.create_string_buffer(2048)
                must(info(device, code, len(b), b, None))
                return ty.from_buffer(b).value if ty else b.value.decode()

            facts = {
                a: field(k, t)
                for a, k, t in [
                    ("name", 0x102B, None),
                    ("vendor", 0x102C, None),
                    ("driver", 0x102D, None),
                    ("version", 0x102F, None),
                    ("host_unified_memory", 0x1035, U),
                    ("max_workgroup", 0x1004, S),
                    ("global_bytes", 0x101F, T),
                    ("max_alloc_bytes", 0x1010, T),
                    ("units", 0x1002, U),
                ]
            }
            if "Intel" in facts["vendor"] and facts["host_unified_memory"]:
                return P(d), facts
    raise RuntimeError("No Intel unified-memory OpenCL GPU")


class GPU:
    def __init__(self, source):
        d, self.facts = discover()
        self.device = d
        e = I()
        self.ctx = context(None, 1, ref(d), None, None, ref(e))
        must(e.value)
        self.q = queue(self.ctx, d, 2, ref(e))
        must(e.value)
        s = C.c_char_p(source.encode())
        self.prog = program(self.ctx, 1, ref(s), None, ref(e))
        must(e.value)
        r = build(self.prog, 1, ref(d), b"-cl-std=CL1.2", None, None)
        if r:
            b = C.create_string_buffer(65536)
            must(blog(self.prog, d, 0x1183, len(b), b, None))
            raise RuntimeError(b.value.decode())
        self.kernels = {}
        self.bufs = []
        self.sizes = {}

    def alloc(self, name, a):
        size, ptr = (a, None) if isinstance(a, int) else (a.nbytes, a.ctypes.data)
        e = I()
        x = P(buffer(self.ctx, 1 if ptr is None else 4 | 32, size, ptr, ref(e)))
        must(e.value)
        self.bufs.append(x)
        self.sizes[name] = size
        return x

    def clear(self):
        must(finish(self.q))
        for b in self.bufs:
            must(release_mem(b))
        self.bufs.clear()
        self.sizes.clear()

    def launch(self, name, n, *params):
        if name not in self.kernels:
            e = I()
            self.kernels[name] = kernel(self.prog, name.encode(), ref(e))
            must(e.value)
        k = self.kernels[name]
        for i, a in enumerate(params):
            if isinstance(a, int):
                a = I(a)
            must(arg(k, i, C.sizeof(a), ref(a)))
        ev = P()
        assert n % 128 == 0
        must(enqueue(self.q, k, 1, None, ref(S(n)), ref(S(128)), 0, None, ref(ev)))
        return ev

    def elapsed(self, events):
        must(finish(self.q))
        out = []
        for ev in events:
            a = T()
            b = T()
            must(profile(ev, 0x1282, 8, ref(a), None))
            must(profile(ev, 0x1283, 8, ref(b), None))
            must(release_event(ev))
            out.append((a.value, b.value))
        return [(b - a) * 1e-6 for a, b in out], (out[-1][1] - out[0][0]) * 1e-6

    def get(self, b, a):
        must(read(self.q, b, 1, 0, a.nbytes, a.ctypes.data, 0, None, None))


if __name__ == "__main__":
    print(discover())
