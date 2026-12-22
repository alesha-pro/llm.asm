"""os/app_store.inc: apps saved on the boot partition and loaded again.

Runs it in this process (build/libapp_store_test.so) over the real FAT driver
and volumes that mkfs.fat made, with a stand-in for the app registry. mtools
and fsck.fat read what it saved; it loads what they put there.

    python3 tests/test_app_store.py build/libapp_store_test.so
"""
import ctypes
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_fat as T                    # the disk, the volumes, mtools and fsck.fat (takes the library from argv)

T.WORK = T.Path("build/app_store_test")  # its own files: the two can run at the same time
T.WORK.mkdir(parents=True, exist_ok=True)

LIB = T.LIB
OK, E_IO, E_NOFS, E_CORRUPT, E_NOTFOUND, E_FULL, E_NAME, E_BIG, E_TYPE, E_DIRFULL, E_WP, E_NOTMOUNTED = range(12)
E_CLASH, E_LANG, E_COMPILE = 20, 21, 22
C, WEB, ASM = 1, 2, 3
READY, ERROR = 1, 2
SRC_CAP, SLOTS = 16384, 16

LIB.t_as_put.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
LIB.t_as_meta.argtypes = [ctypes.c_uint]
LIB.t_as_meta.restype = ctypes.c_void_p
LIB.t_as_src.argtypes = [ctypes.c_uint]
LIB.t_as_src.restype = ctypes.c_void_p
LIB.t_as_fname.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_char_p]
LIB.t_as_save.argtypes = [ctypes.c_uint]
LIB.t_as_save_all.argtypes = [ctypes.POINTER(ctypes.c_uint)]
LIB.t_as_load.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint]
LIB.t_as_load_all.argtypes = [ctypes.POINTER(ctypes.c_uint)]
LIB.t_as_text.argtypes = [ctypes.c_int]
LIB.t_as_text.restype = ctypes.c_char_p
LIB.t_as_ext.argtypes = [ctypes.c_char_p]


def fnv16(name):
    h = 0x811C9DC5
    for b in name:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return (h ^ h >> 16) & 0xFFFF


def file_of(name, lang=C):
    """The file an app is saved in, worked out here."""
    name = name.encode() if isinstance(name, str) else name
    ext = "C" if lang == C else "HTM"
    if len(name) <= 8 and all(chr(b) in "abcdefghijklmnopqrstuvwxyz0123456789_-" for b in name):
        return f"{name.decode().upper()}.{ext}"
    four = "".join(chr(b).upper() if chr(b).isascii() and chr(b).isalnum() else "_" for b in name[:4]).ljust(4, "_")
    return f"{four}{fnv16(name):04X}.{ext}"


def header(name, lang=C):
    name = name.encode() if isinstance(name, str) else name
    return b"// llm.asm app: " + name + b"\n" if lang == C else b"<!-- llm.asm app: " + name + b" -->\n"


def fname(name, lang=C, length=None):
    name = name.encode() if isinstance(name, str) else name
    out = ctypes.create_string_buffer(13)
    rc = LIB.t_as_fname(name, len(name) if length is None else length, lang, out)
    return rc, out.value.decode()


def put(name, src, lang=C, open_=0):
    name = name.encode() if isinstance(name, str) else name
    return LIB.t_as_put(name, len(name), src, len(src), lang, open_)


def apps():
    """The registry: {name: (language, status, source, open)}."""
    out = {}
    for slot in range(SLOTS):
        meta = ctypes.string_at(LIB.t_as_meta(slot), 256)
        lang, status, length = struct.unpack_from("<III", meta, 32)
        if lang:
            out[meta[:32].split(b"\0")[0].decode("latin-1")] = (
                lang, status, ctypes.string_at(LIB.t_as_src(slot), length), struct.unpack_from("<I", meta, 240)[0])
    return out


def slot_of(name):
    for slot in range(SLOTS):
        if ctypes.string_at(LIB.t_as_meta(slot), 32).split(b"\0")[0] == name.encode():
            return slot
    raise KeyError(name)


def save_all():
    failed = ctypes.c_uint(99)
    return LIB.t_as_save_all(ctypes.byref(failed)), failed.value


def load_all():
    failed = ctypes.c_uint(99)
    return LIB.t_as_load_all(ctypes.byref(failed)), failed.value


def load(name, open_=0):
    return LIB.t_as_load(name.encode(), len(name), open_)


class Case(T.Case):
    def setUp(self):
        LIB.t_as_reset()

    def reboot(self, d):
        """The registry is empty again, and the volume is as the disk left it."""
        LIB.t_as_reset()
        return self.disk(d.vol())


class FileNames(Case):
    def test_table(self):
        for name, lang, want in (
            ("calc", C, "CALC.C"), ("calc", WEB, "CALC.HTM"), ("a", C, "A.C"), ("snake_42", C, "SNAKE_42.C"),
            ("my-app", WEB, "MY-APP.HTM"), ("12345678", C, "12345678.C"),
            ("123456789", C, None), ("Calc", C, None), ("snake_game", C, None), ("my app", C, None),
            ("a.b", C, None), ("x~1", C, None), ("ab", WEB, "AB.HTM"), ("A", C, None), ("!", C, None),
            ("a" * 31, C, None), ("a:b@c", C, None), ("a[b`c", C, None), ("9/z{", WEB, None), ("Zz09", C, None),
        ):
            with self.subTest(name=name):
                want = want or file_of(name, lang)
                self.assertEqual(fname(name, lang), (OK, want))
                self.assertEqual(file_of(name, lang), want)
                base, ext = want.split(".")
                self.assertTrue(1 <= len(base) <= 8 and base.replace("_", "").replace("-", "").isalnum() and base == base.upper(), want)
        self.assertEqual(fname("Calc")[1], f"CALC{fnv16(b'Calc'):04X}.C")
        self.assertEqual(fname("my app")[1], f"MY_A{fnv16(b'my app'):04X}.C")
        self.assertEqual(fname("!")[1], f"____{fnv16(b'!'):04X}.C")
        self.assertEqual(fname("a:b@c")[1], f"A_B_{fnv16(b'a:b@c'):04X}.C")
        self.assertEqual(fname("a[b`c")[1], f"A_B_{fnv16(b'a[b`c'):04X}.C")
        self.assertEqual(fname("9/z{", WEB)[1], f"9_Z_{fnv16(b'9/z{'):04X}.HTM")
        self.assertEqual(fname("Zz09")[1], f"ZZ09{fnv16(b'Zz09'):04X}.C")
        self.assertEqual(fname(b"Azzz", length=1), (OK, f"A___{fnv16(b'A'):04X}.C"))   # the length counts, not what follows
        self.assertEqual(fname(b"abc", length=0)[0], E_NAME)

    def test_which_files_are_apps(self):
        for file, lang in (("A.C", C), ("ABCDEFGH.C", C), ("A.HTM", WEB), ("ABCDEFGH.HTM", WEB), ("A.H", 0), ("A.CC", 0),
                           ("A.CPP", 0), ("A.HT", 0), ("A.HTX", 0), ("A.XTM", 0), ("A.HXM", 0), ("A.TXT", 0), ("C", 0),
                           ("HTM", 0), ("ABCDEFGH", 0), ("A.D", 0), ("A.B", 0), ("C.TXT", 0), ("HTM.BIN", 0)):
            with self.subTest(file=file):
                self.assertEqual(LIB.t_as_ext(file.encode()), lang)

    def test_names_that_cannot_be_saved(self):
        for bad in (b"", b"a" * 32, b"a\nb", b"a\x00b", b"tab\there", b"\x7f", b"caf\xc3\xa9", b"a<b", b"a>b", b"\x1f"):
            with self.subTest(name=bad):
                self.assertEqual(fname(bad)[0], E_NAME)
        self.assertEqual(fname("calc", ASM)[0], E_LANG)
        self.assertEqual(fname("calc", 0)[0], E_LANG)

    def test_different_names_different_files(self):
        names = ["calc", "Calc", "CALC", "calc ", "calc2", "calculator", "calculator2", "calc.c", "cal", "c", "calc_", "calc-"]
        files = {fname(n)[1] for n in names}
        self.assertEqual(len(files), len(names), sorted(files))


class SaveAndLoad(Case):
    APPS = {
        "calc": (C, b"int main(){return 0;}\n"),
        "page": (WEB, b"<!DOCTYPE html><html><body>hi</body></html>"),
        "Snake Game 2": (C, b"void on_draw(){clear(0);}\n"),
        "a much longer name, 31 chars!!!": (WEB, b"<p>x</p>"),
        "empty": (C, b""),
        "big": (C, T.blob(SRC_CAP - 2).replace(b"#", b"*")),      # the largest the registry takes
        "tricky": (C, b"// llm.asm app: other\nint x;\n"),      # its own first line looks like ours
        "trickyw": (WEB, b"<!-- llm.asm app: other -->\n<p>"),
        "nolf": (C, b"int x;"),
        "crlf": (C, b"int x;\r\nint y;\r\n"),
    }

    def fill(self):
        for name, (lang, src) in self.APPS.items():
            self.assertGreaterEqual(put(name, src, lang), 0, name)

    def test_saved_files_are_the_source_under_one_line(self):
        for label, make in (("FAT16", T.F16), ("FAT32 as the USB image has it", T.ESP)):
            LIB.t_as_reset()
            d = self.disk(make())
            self.fill()
            self.assertEqual(save_all(), (len(self.APPS), 0))
            img = self.clean(d)
            with self.subTest(volume=label):
                self.assertEqual(img.names("LLMASM"), sorted(file_of(n, lang) for n, (lang, _) in self.APPS.items()))
                for name, (lang, src) in self.APPS.items():
                    self.assertEqual(img.get("LLMASM/" + file_of(name, lang)), header(name, lang) + src, name)

    def test_after_a_reboot_the_apps_are_back(self):
        for label, make in (("FAT16", T.F16), ("FAT32", T.F32)):
            LIB.t_as_reset()
            d = self.disk(make())
            self.fill()
            self.assertEqual(save_all(), (len(self.APPS), 0))
            d = self.reboot(d)
            self.assertEqual(apps(), {})
            writes = LIB.t_get(T.S_WCALLS)
            with self.subTest(volume=label):
                self.assertEqual(load_all(), (len(self.APPS), 0))
                self.assertEqual(apps(), {n: (lang, READY, src, 0) for n, (lang, src) in self.APPS.items()})
                self.assertEqual(LIB.t_get(T.S_WCALLS), writes)     # loading writes nothing
                self.assertEqual(d.read("CALC.C"), (E_NOTFOUND, 0))  # and is back in the root when done

    def test_saving_again_replaces(self):
        d = self.disk(T.F16())
        put("calc", b"int v1;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        put("calc", b"int version_two;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        img = self.clean(d)
        self.assertEqual(img.names("LLMASM"), ["CALC.C"])
        self.assertEqual(img.get("LLMASM/CALC.C"), header("calc") + b"int version_two;")
        put("calc", b"<p>now a page</p>", WEB)                  # another language: retires the old file
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.HTM"])
        put("calc", b"<p>changed in ram</p>", WEB)
        self.assertEqual(load("calc"), OK)
        self.assertEqual(apps()["calc"], (WEB, READY, b"<p>now a page</p>", 0))
        d = self.reboot(d)
        self.assertEqual(load_all(), (1, 0))
        self.assertEqual(apps()["calc"], (WEB, READY, b"<p>now a page</p>", 0))
        # Switch back to C: CALC.HTM is retired so reboot loads the C version.
        put("calc", b"int back_to_c;", C)
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.C"])
        d = self.reboot(d)
        self.assertEqual(load_all(), (1, 0))
        self.assertEqual(apps()["calc"], (C, READY, b"int back_to_c;", 0))
        # Alternate-language file owned by a DIFFERENT app must NOT be deleted.
        img = d.img()
        img.put(header("other app", WEB) + b"<p>keep me</p>", "LLMASM/CALC.HTM")
        d = self.disk(img.bytes())
        put("calc", b"int v3;", C)
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.C", "CALC.HTM"])

    def test_load_one_brings_the_saved_version_back(self):
        d = self.disk(T.F16())
        put("calc", b"int saved;")
        put("page", b"<p>saved</p>", WEB)
        self.assertEqual(save_all(), (2, 0))
        put("calc", b"int changed_in_ram;")
        put("page", b"<p>changed</p>", WEB)
        self.assertEqual(load("calc", open_=1), OK)
        self.assertEqual(d.read("CALC.C"), (E_NOTFOUND, 0))     # back in the root
        self.assertEqual(apps()["calc"], (C, READY, b"int saved;", 1))
        self.assertEqual(apps()["page"], (WEB, READY, b"<p>changed</p>", 0))
        self.assertEqual(load("page"), OK)
        self.assertEqual(apps()["page"], (WEB, READY, b"<p>saved</p>", 0))
        self.assertEqual(load("none"), E_NOTFOUND)
        self.assertEqual(load("a\nb"), E_NAME)
        self.assertEqual(d.read("CALC.C"), (E_NOTFOUND, 0))     # back in the root

    def test_nothing_saved_yet(self):
        d = self.disk(T.Img(T.ESP()).put(b"x", "A.C").bytes())
        before = d.vol()
        self.assertEqual(load_all(), (0, 0))
        self.assertEqual(load("calc"), E_NOTFOUND)
        self.assertEqual(apps(), {})
        self.assertEqual(d.vol(), before)                       # booting makes no directory
        self.assertEqual(LIB.t_get(T.S_WCALLS), 0)

    def test_the_untouched_built_in_app_is_not_saved_with_the_rest(self):
        d = self.disk(T.F16())
        put("sysmon", b"int builtin;")
        put("calc", b"int a;")
        self.assertEqual(save_all(), (1, 0))
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.C"])
        put("sysmon", b"int changed;")                          # changed: it is the user's now
        self.assertEqual(save_all(), (2, 0))
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.C", "SYSMON.C"])
        put("sysmon", b"int builtin;")
        put("other", b"int builtin;")                           # the same source under another name is not it
        self.assertEqual(LIB.t_as_save(slot_of("sysmon")), OK)  # and asked for by name, it is saved
        self.assertEqual(save_all(), (2, 0))
        self.assertEqual(self.clean(d).get("LLMASM/SYSMON.C"), header("sysmon") + b"int builtin;")

    def test_save_an_empty_slot(self):
        self.disk(T.F16())
        self.assertEqual(LIB.t_as_save(3), E_NOTFOUND)
        self.assertEqual(save_all(), (0, 0))


class FilesFromElsewhere(Case):
    def volume(self, files, make=T.F16):
        img = T.Img(make())
        img.run("mmd", "::/LLMASM")
        for name, data in files.items():
            img.put(data, "LLMASM/" + name)
        return img

    def test_a_file_put_there_by_hand_is_an_app(self):
        img = self.volume({"HELLO.C": b"int main(){}\n", "PAGE.HTM": b"<p>hi</p>", "My Program.c": b"int p;\n",
                           "NOTES.TXT": b"not an app", "DATA.BIN": b"\x00\x01", "NOEXT": b"x", "X.CPP": b"x", "C": b"x", "HTM": b"x",
                           "X.CC": b"x", "X.H": b"x", "X.HT": b"x"})
        img.run("mmd", "::/LLMASM/SUB.C")                       # a directory, whatever its name
        self.disk(img.bytes())
        self.assertEqual(load_all(), (3, 0))
        self.assertEqual(apps(), {"hello": (C, READY, b"int main(){}\n", 0), "page": (WEB, READY, b"<p>hi</p>", 0),
                                  "myprog~1": (C, READY, b"int p;\n", 0)})

    def test_edited_on_a_pc_keeps_its_name(self):
        d = self.disk(T.F16())
        put("Snake Game 2", b"int old;")
        self.assertEqual(save_all(), (1, 0))
        img = d.img()
        file = "LLMASM/" + file_of("Snake Game 2")
        img.put(img.get(file).replace(b"int old;", b"int edited_elsewhere;\n"), file)
        self.reboot(Case.disk(self, img.bytes()))
        self.assertEqual(load_all(), (1, 0))
        self.assertEqual(apps(), {"Snake Game 2": (C, READY, b"int edited_elsewhere;\n", 0)})

    def test_crlf_headers_keep_app_identity(self):
        d = self.disk(T.F16())
        put("Self Test", b"int a = 1;\n", C)
        put("Self Web", b"<p>hi</p>\n", WEB)
        self.assertEqual(save_all(), (2, 0))
        img = d.img()
        fc = "LLMASM/" + file_of("Self Test", C)
        fw = "LLMASM/" + file_of("Self Web", WEB)
        img.put(img.get(fc).replace(b"\n", b"\r\n"), fc)
        img.put(img.get(fw).replace(b"\n", b"\r\n"), fw)
        d = self.reboot(Case.disk(self, img.bytes()))
        self.assertEqual(load_all(), (2, 0))
        self.assertEqual(apps(), {
            "Self Test": (C, READY, b"int a = 1;\r\n", 0),
            "Self Web": (WEB, READY, b"<p>hi</p>\r\n", 0),
        })
        put("Self Test", b"int modified;", C)
        put("Self Web", b"<p>mod</p>", WEB)
        self.assertEqual(load("Self Test"), OK)
        self.assertEqual(load("Self Web"), OK)
        self.assertEqual(apps()["Self Test"][2], b"int a = 1;\r\n")
        self.assertEqual(apps()["Self Web"][2], b"<p>hi</p>\r\n")
        # Re-saving over the CRLF-edited files must recognize ownership, not report a clash.
        self.assertEqual(LIB.t_as_save(slot_of("Self Test")), OK)
        self.assertEqual(LIB.t_as_save(slot_of("Self Web")), OK)

    def test_imported_filename_roundtrip_load_and_save(self):
        # Imported file whose 8.3 stem contains '~' (MYPROG~1.C) or a hand-named file with
        # a header (CUSTOM.C for "My Fancy App") must be findable by app_store_load and retired
        # when saved under its canonical filename so reboot never restores stale source.
        img = self.volume({
            "MYPROG~1.C": b"int v1;\n",
            "CUSTOM.C": header("My Fancy App", C) + b"int old;\n",
        })
        d = self.disk(img.bytes())
        self.assertEqual(load_all(), (2, 0))
        self.assertEqual(apps()["myprog~1"], (C, READY, b"int v1;\n", 0))
        self.assertEqual(apps()["My Fancy App"], (C, READY, b"int old;\n", 0))
        # app_store_load must find both imported/hand-named files.
        put("myprog~1", b"int ram_edit;", C)
        put("My Fancy App", b"int ram_edit;", C)
        self.assertEqual(load("myprog~1"), OK)
        self.assertEqual(load("My Fancy App"), OK)
        self.assertEqual(apps()["myprog~1"][2], b"int v1;\n")
        self.assertEqual(apps()["My Fancy App"][2], b"int old;\n")
        # Saving edits must retire MYPROG~1.C and CUSTOM.C so only canonical files remain.
        put("myprog~1", b"int v2;\n", C)
        put("My Fancy App", b"int new;\n", C)
        self.assertEqual(LIB.t_as_save(slot_of("myprog~1")), OK)
        self.assertEqual(LIB.t_as_save(slot_of("My Fancy App")), OK)
        self.assertEqual(self.clean(d).names("LLMASM"), sorted([file_of("myprog~1", C), file_of("My Fancy App", C)]))
        d = self.reboot(d)
        self.assertEqual(load_all(), (2, 0))
        self.assertEqual(apps()["myprog~1"][2], b"int v2;\n")
        self.assertEqual(apps()["My Fancy App"][2], b"int new;\n")

    def test_unsupported_filename_beside_supported_apps(self):
        # An externally copied valid FAT short name outside fat_read's subset (e.g. '$')
        # must be skipped per-entry by app_store_scan without blocking saves or loads of
        # unrelated apps, while real I/O errors during the scan still propagate.
        img = self.volume({
            "DRAFT$.C": b"int draft;\n",
            "MYPROG~1.C": b"int v1;\n",
        })
        d = self.disk(img.bytes())
        put("calc", b"int a;\n", C)
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.assertEqual(load("myprog~1"), OK)
        self.assertEqual(apps()["myprog~1"][2], b"int v1;\n")
        put("myprog~1", b"int v2;\n", C)
        self.assertEqual(LIB.t_as_save(slot_of("myprog~1")), OK)
        self.assertEqual(
            self.clean(d).names("LLMASM"),
            sorted(["DRAFT$.C", "CALC.C", file_of("myprog~1", C)]),
        )
        # Reboot: DRAFT$.C is counted as not loaded while both supported apps load cleanly.
        d = self.reboot(d)
        self.assertEqual(load_all(), (2, 1))
        self.assertEqual(apps()["calc"][2], b"int a;\n")
        self.assertEqual(apps()["myprog~1"][2], b"int v2;\n")
        # Real I/O error during save scan still propagates as E_IO.
        vol = d.vol()
        put("calc", b"int a2;\n", C)
        d = self.disk(vol)
        r0 = LIB.t_get(T.S_READS)
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        reads = LIB.t_get(T.S_READS) - r0
        for n in range(1, reads + 1):
            d = self.disk(vol)
            LIB.t_set(T.S_RFAIL, n)
            self.assertEqual(LIB.t_as_save(slot_of("calc")), E_IO, n)

    def test_first_lines_that_are_not_ours(self):
        for first, why in ((b"// llm.asm app: \n", "no name"), (b"// llm.asm app: " + b"n" * 32 + b"\n", "name too long"),
                           (b"// llm.asm app: no line end", "no line end"), (b"// llm.asm app: a\tb\n", "control character"),
                           (b"//llm.asm app: x\n", "not the words"), (b"// llm.asm APP: x\n", "not the words, by one letter"),
                           (b"// llm.asm app: caf\xc3\xa9\n", "not ASCII"), (b"// llm.asm app: x", "ends in the name"),
                           (b"// llm", "ends in the words"), (b"<!-- llm.asm app: x -->\n", "the other language's")):
            with self.subTest(why=why):
                LIB.t_as_reset()
                self.disk(self.volume({"FILE.C": first + b"int x;"}).bytes())
                self.assertEqual(load_all(), (1, 0))
                self.assertEqual(apps(), {"file": (C, READY, first + b"int x;", 0)})     # the line is source
        for first, why in ((b"<!-- llm.asm app: x\n", "no end"), (b"<!-- llm.asm app:  -->\n", "no name"),
                           (b"<!-- llm.asm app: a bcd\n", "no end, a line end where it could be"),
                           (b"<!-- llm.asm app: x --", "ends in the end"),
                           (b"<!-- llm.asm app: x -->", "no line end"), (b"// llm.asm app: x\n", "the other language's")):
            with self.subTest(why=why, lang="web"):
                LIB.t_as_reset()
                self.disk(self.volume({"FILE.HTM": first + b"<p>"}).bytes())
                self.assertEqual(load_all(), (1, 0))
                self.assertEqual(apps(), {"file": (WEB, READY, first + b"<p>", 0)})
        LIB.t_as_reset()                                        # and the shortest that are
        self.disk(self.volume({"A.C": b"// llm.asm app: x\n", "B.HTM": b"<!-- llm.asm app: y -->\n"}).bytes())
        self.assertEqual(load_all(), (2, 0))
        self.assertEqual(apps(), {"x": (C, READY, b"", 0), "y": (WEB, READY, b"", 0)})

    def test_a_short_file_is_not_read_past_its_end(self):
        # What the file before it left in memory must not become part of it. Directory order is as copied.
        for a, b, lang, ext in ((b"// llm.asm app: x1234\nint q;", b"// llm.asm app: ab", C, "C"),
                                (b"// llm.asm app: x\nint q;", b"// llm", C, "C"),
                                (b"<!-- llm.asm app: x -->\n<p>", b"<!-- llm.asm app: x -->", WEB, "HTM"),
                                (b"<!-- llm.asm app: x -->\n<p>", b"<!-- llm.asm app: x", WEB, "HTM")):
            with self.subTest(short=b):
                LIB.t_as_reset()
                self.disk(self.volume({"A." + ext: a, "B." + ext: b}).bytes())
                self.assertEqual(load_all(), (2, 0))
                got = apps()
                self.assertEqual(got["b"], (lang, READY, b, 0))
                self.assertEqual(len(got), 2)

    def test_the_directory_is_a_file(self):
        img = T.Img(T.F16()).put(b"not a directory", "LLMASM").put(header("calc") + b"int root;", "CALC.C")
        d = self.disk(img.bytes())
        before = d.vol()
        put("calc", b"int a;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_TYPE)
        self.assertEqual(save_all(), (0, 1))
        self.assertEqual(load("calc"), E_TYPE)
        self.assertEqual(load_all(), (0, 0))
        self.assertEqual(apps(), {"calc": (C, READY, b"int a;", 0)})    # the file of that name in the root is no app
        self.assertEqual(d.vol(), before)

    def test_load_by_name(self):
        files = {"HAND.C": b"int by_hand;", "BROKEN.C": header("broken") + b"#error\n", "CALC.C": bytes(SRC_CAP + 500),
                 "TWO.C": header("other one") + b"int a;", "TWO.HTM": header("other two", WEB) + b"<p>"}
        d = self.disk(self.volume(files).bytes())
        self.assertEqual(load("hand"), OK)                      # no first line: the file's name
        self.assertEqual(apps(), {"hand": (C, READY, b"int by_hand;", 0)})
        self.assertEqual(load("broken"), E_COMPILE)
        self.assertEqual(apps()["broken"][1], ERROR)
        self.assertEqual(load("calc"), E_NOTFOUND)              # too large to be an app
        self.assertEqual(load("two"), E_NOTFOUND)               # both files are other apps'
        self.assertEqual(len(apps()), 2)
        r0 = LIB.t_get(T.S_READS)
        put("hand", b"int in_ram;")
        self.assertEqual(load("hand"), OK)
        reads = LIB.t_get(T.S_READS) - r0
        for n in range(1, reads + 1):                           # a read that fails: said so, RAM as it was
            put("hand", b"int in_ram;")
            d = self.disk(d.vol())
            LIB.t_set(T.S_RFAIL, n)
            self.assertEqual(load("hand"), E_IO, n)
            self.assertEqual(apps()["hand"][2], b"int in_ram;", n)

    def test_files_that_cannot_be_apps_are_counted_and_the_rest_load(self):
        files = {"GOOD1.C": b"int a;", "BROKEN.C": b"int a;\n#error\n", "HUGE.C": bytes(SRC_CAP + 200),
                 "EDGE.C": b"x" * (SRC_CAP - 2), "OVER.C": b"x" * (SRC_CAP - 1), "GOOD2.HTM": b"<p>"}
        self.disk(self.volume(files).bytes())
        self.assertEqual(load_all(), (3, 3))
        got = apps()
        self.assertEqual({n: v[:3] for n, v in got.items() if v[1] == READY},
                         {"good1": (C, READY, b"int a;"), "good2": (WEB, READY, b"<p>"), "edge": (C, READY, b"x" * (SRC_CAP - 2))})
        self.assertEqual(got["broken"][1], ERROR)               # there to be read and repaired
        self.assertNotIn("huge", got)
        self.assertNotIn("over", got)

    def test_more_files_than_the_registry_holds(self):
        files = {f"APP{i}.C": b"int a%d;" % i for i in range(SLOTS + 6)}
        self.disk(self.volume(files).bytes())
        put("sysmon", b"int builtin;")                          # one is taken at boot
        self.assertEqual(load_all(), (SLOTS - 1, 7))
        self.assertEqual(len(apps()), SLOTS)

    def test_a_saved_app_replaces_the_built_in_one_of_its_name(self):
        self.disk(self.volume({"SYSMON.C": header("sysmon") + b"int mine;"}).bytes())
        put("sysmon", b"int builtin;")
        self.assertEqual(load_all(), (1, 0))
        self.assertEqual(apps(), {"sysmon": (C, READY, b"int mine;", 0)})

    def test_more_files_than_one_listing_holds(self):
        big = T.blob(9000).replace(b"#", b"*")
        files = {"FIRST.C": big}
        files.update({f"N{i}.TXT": b"x" for i in range(70)})    # 70 files that are no apps
        files.update({"LAST.C": b"int last;", "LAST2.HTM": b"<p>"})
        d = self.disk(self.volume(files).put(b"in the root", "ROOT.TXT").bytes())
        self.assertEqual(load_all(), (3, 0))
        self.assertEqual(apps(), {"first": (C, READY, big, 0), "last": (C, READY, b"int last;", 0), "last2": (WEB, READY, b"<p>", 0)})
        self.assertEqual(d.read("ROOT.TXT"), (OK, b"in the root"))      # back in the root when done

    def test_another_apps_file_is_not_overwritten(self):
        taken = header("someone else") + b"int theirs;"
        d = self.disk(self.volume({"CALC.C": taken, "PLAIN.C": b"int by_hand;", "SAME.C": header("sama") + b"int s;",
                                   "LONGER.C": header("longer2") + b"int l;", "SHORTER.C": header("shorte") + b"int l;"}).bytes())
        put("calc", b"int mine;")
        before = d.vol()
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_CLASH)
        for name in ("same", "longer", "shorter"):              # a name of the same length, one that goes on, one that stops
            put(name, b"int mine;")
            self.assertEqual(LIB.t_as_save(slot_of(name)), E_CLASH, name)
        self.assertEqual(d.vol(), before)
        LIB.t_as_reset()
        put("calc", b"int mine;")
        put("plain", b"int mine;")
        self.assertEqual(LIB.t_as_save(slot_of("plain")), OK)   # that one is this app: no first line, its name
        img = self.clean(d)
        self.assertEqual(img.get("LLMASM/CALC.C"), taken)
        self.assertEqual(img.get("LLMASM/PLAIN.C"), header("plain") + b"int mine;")
        self.assertEqual(save_all(), (1, 1))
        self.assertEqual(load("calc"), E_NOTFOUND)              # nor loaded as this app
        self.assertEqual(apps()["calc"][2], b"int mine;")
        huge = self.volume({"CALC.C": bytes(SRC_CAP + 500)})    # nor is a file that cannot be one of ours
        d = self.disk(huge.bytes())
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_CLASH)
        self.assertEqual(d.img().get("LLMASM/CALC.C"), bytes(SRC_CAP + 500))


class WhenItCannot(Case):
    def test_apps_that_cannot_be_saved_do_not_stop_the_others(self):
        d = self.disk(T.F16())
        put("good", b"int a;")
        put("bad\tname", b"int b;")
        put("asm", b"mov eax,1", ASM)
        put("also good", b"<p>", WEB)
        self.assertEqual(save_all(), (2, 2))
        self.assertEqual(LIB.t_as_save(slot_of("bad\tname")), E_NAME)
        self.assertEqual(LIB.t_as_save(slot_of("asm")), E_LANG)
        self.assertEqual(self.clean(d).names("LLMASM"), sorted([file_of("good"), file_of("also good", WEB)]))

    def test_no_file_system(self):
        self.disk(bytes(1 << 20), mount=False)
        put("calc", b"int a;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_NOTMOUNTED)
        self.assertEqual(save_all(), (0, 1))
        self.assertEqual(load_all(), (0, 0))
        self.assertEqual(load("calc"), E_NOTMOUNTED)
        self.assertEqual(LIB.t_get(T.S_WCALLS) + LIB.t_get(T.S_READS), 0)
        self.assertEqual(apps(), {"calc": (C, READY, b"int a;", 0)})

    def test_write_protected_and_full(self):
        d = self.disk(T.F16())
        put("calc", b"int a;")
        LIB.t_set(T.S_WP, 1)
        before = d.vol()
        self.assertEqual(LIB.t_as_save(slot_of("calc")), E_WP)
        self.assertEqual(save_all(), (0, 1))
        self.assertEqual(d.vol(), before)
        img = T.Img(T.F16())
        img.put(bytes(img.free() * 512 - 1024), "FILL.BIN")     # two clusters left: the directory and one more
        d = self.disk(img.bytes())
        put("big", b"x" * 3000)
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        self.assertEqual(LIB.t_as_save(slot_of("big")), E_FULL)
        self.assertEqual(self.clean(d).names("LLMASM"), ["CALC.C"])
        self.assertEqual(d.read("FILL.BIN", cap=16)[0], E_BIG)  # back in the root after a failure, too

    def test_read_errors_while_saving_again(self):
        d = self.disk(T.F16())
        put("calc", b"int v1;")
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        vol = d.vol()
        put("calc", b"int v2;")
        d = self.disk(vol)
        r0 = LIB.t_get(T.S_READS)
        self.assertEqual(LIB.t_as_save(slot_of("calc")), OK)
        reads = LIB.t_get(T.S_READS) - r0
        for n in range(1, reads + 1):
            d = self.disk(vol)
            LIB.t_set(T.S_RFAIL, n)
            self.assertEqual(LIB.t_as_save(slot_of("calc")), E_IO, n)
            img = d.img()
            self.assertEqual(T.damage(img.fsck()[1]), [], n)        # nothing worse than clusters to reclaim
            self.assertEqual(img.get("LLMASM/CALC.C"), header("calc") + b"int v1;", n)

    def test_read_errors_while_loading(self):
        d = self.disk(T.F16())
        for i in range(5):
            put(f"app{i}", b"int a%d;" % i)
        self.assertEqual(save_all(), (5, 0))
        vol = d.vol()
        d = self.reboot(d)
        r0 = LIB.t_get(T.S_READS)
        self.assertEqual(load_all(), (5, 0))
        reads = LIB.t_get(T.S_READS) - r0
        for n in range(1, reads + 1):
            LIB.t_as_reset()
            d = self.disk(vol)
            LIB.t_set(T.S_RFAIL, n)
            loaded, failed = load_all()
            self.assertLessEqual(loaded, 5, n)
            for name, (lang, status, src, _) in apps().items():  # what did load is exact
                self.assertEqual((lang, status, src), (C, READY, b"int a%s;" % name[3:].encode()), n)
            self.assertEqual(d.vol(), vol)
            self.assertEqual(d.read("NONE.C"), (E_NOTFOUND, 0))  # back in the root

    def test_every_error_has_a_sentence(self):
        texts = {code: LIB.t_as_text(code) for code in list(range(1, 12)) + [E_CLASH, E_LANG, E_COMPILE]}
        self.assertEqual(len(set(texts.values())), len(texts))
        self.assertTrue(all(len(t) > 10 for t in texts.values()))
        self.assertIn(b"saved", texts[E_NOTFOUND])              # its own words where the driver's would mislead
        self.assertIn(b"31", texts[E_NAME])
        self.assertIn(b"RAM", texts[E_NOTMOUNTED])


if __name__ == "__main__":
    unittest.main(verbosity=1)
