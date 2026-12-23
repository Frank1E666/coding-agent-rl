"""Failing tests leave the agent's copy of a test file; everything else in it keeps working."""
import ast
import textwrap

import pytest

from coding_agent_rl.sealing import by_file, imported_names, pack, seal_files, split_node_id, strip_tests, unpack


def strip(source, *names, keep=frozenset()):
    sealed = strip_tests(textwrap.dedent(source), {tuple(name.split("::")) for name in names}, keep)
    if sealed.text is not None:
        ast.parse(sealed.text)
    return sealed


@pytest.mark.parametrize("node_id, expected", [
    ("tests/test_a.py::test_x", ("tests/test_a.py", ("test_x",))),
    ("tests/test_a.py::TestX::test_y[a::b-1]", ("tests/test_a.py", ("TestX", "test_y"))),
    ("README.rst::README.rst", ("README.rst", ("README.rst",))),
    ("tests/test_a.py", ("tests/test_a.py", ())),
])
def test_node_ids(node_id, expected):
    assert split_node_id(node_id) == expected


def test_parameters_of_one_test_count_once():
    assert by_file(["t.py::f[1]", "t.py::f[2]", "t.py::g"]) == {"t.py": {("f",), ("g",)}}


def test_removes_the_function_with_its_decorators_and_comment():
    sealed = strip("""\
        import pytest

        def test_kept():
            assert True

        # Regression: clear() must raise.
        @pytest.mark.parametrize("x", [1, 2])
        def test_gone(x):
            assert "secret" and x

        def test_also_kept():
            assert True
        """, "test_gone")
    assert "secret" not in sealed.text and "Regression" not in sealed.text and "parametrize" not in sealed.text
    assert sealed.text.count("def test_") == 2
    assert sealed.removed == ["test_gone"]


def test_methods_and_an_emptied_class():
    source = """\
        class TestA:
            def test_one(self):
                assert 1

            def test_two(self):
                assert 2

        class TestB:
            async def test_only(self):
                assert 3

        class TestC(TestA):
            pass
        """
    sealed = strip(source, "TestA::test_two", "TestB::test_only")
    assert "assert 1" in sealed.text and "assert 2" not in sealed.text and "assert 3" not in sealed.text
    assert "class TestB:\n    pass\n" in sealed.text


def test_same_name_in_two_classes_is_not_confused():
    sealed = strip("""\
        class TestA:
            def test_x(self): assert "a"
        class TestB:
            def test_x(self): assert "b"
        """, "TestB::test_x")
    assert '"a"' in sealed.text and '"b"' not in sealed.text


def test_data_only_the_removed_test_used_goes_too():
    sealed = strip("""\
        import pytest
        RAW = ["expected answer"]
        CASES = [(r, 1) for r in RAW]
        SHARED = [1]
        UNUSED = "was dead before"

        @pytest.mark.parametrize("c", CASES)
        def test_gone(c):
            assert c and SHARED

        def test_kept():
            assert SHARED
        """, "test_gone")
    assert "expected answer" not in sealed.text and "CASES" not in sealed.text
    assert "SHARED = [1]" in sealed.text and "UNUSED" in sealed.text
    assert sealed.removed == ["test_gone", "CASES", "RAW"]


HELPERS = """\
    import pytest

    class Counter:
        def go(self): return "counted for the removed test only"

    def check(x):
        assert x == "the whole expectation"

    def shared(x):
        assert x

    @pytest.fixture
    def answer():
        return "from a fixture"

    @pytest.fixture
    def named_in_text():
        return 1

    class TestA:
        limits = [41, 42]

        def _raises(self):
            assert "expected message"

        def setup_method(self):
            pass

        def test_gone(self, answer, named_in_text):
            self.setup_method()
            check(Counter().go())
            shared(self.limits)
            self._raises()

        @pytest.mark.usefixtures("named_in_text")
        def test_kept(self):
            shared(1)
    """


def test_helpers_only_the_removed_test_used_go_too():
    sealed = strip(HELPERS, "TestA::test_gone")
    for secret in ("counted for", "whole expectation", "from a fixture", "41", "expected message"):
        assert secret not in sealed.text
    for kept in ("def shared", "def named_in_text", "def setup_method", "def test_kept"):
        assert kept in sealed.text
    assert sealed.removed == ["TestA::test_gone", "Counter", "check", "answer", "TestA::limits", "TestA::_raises"]


def test_special_methods_of_other_classes_stay():
    """`super().__init__()` in a removed test's helper once took every other class's __init__ with it (tenacity)."""
    sealed = strip("""\
        class Kept:
            def __init__(self, n): self.n = n

        class Gone(list):
            def __init__(self): super().__init__(["secret"])

        def test_gone(): assert Gone()
        def test_kept(): assert Kept(1).n
        """, "test_gone")
    assert "self.n = n" in sealed.text and "secret" not in sealed.text


def test_helpers_other_files_import_stay():
    assert "def check" in strip(HELPERS, "TestA::test_gone", keep={"check"}).text
    assert "expected message" in strip(HELPERS, "TestA::test_gone", keep=None).text   # star-imported somewhere


def test_a_class_emptied_by_a_helper_stays_valid():
    sealed = strip("""\
        class Tool:
            def only(self): return "secret"

        def test_gone(): assert Tool().only()
        def test_kept(): assert Tool()
        """, "test_gone")
    assert "class Tool:\n    pass\n" in sealed.text and "secret" not in sealed.text


def test_data_a_class_decorator_uses_stays():
    sealed = strip("""\
        import pytest
        CASES = [1]

        def test_gone():
            assert CASES

        @pytest.mark.parametrize("c", CASES)
        class TestKept:
            def test_x(self, c): assert c
        """, "test_gone")
    assert "CASES = [1]" in sealed.text


def test_guarded_and_redefined_tests():
    sealed = strip("""\
        import sys
        if sys.version_info > (3,):
            def test_gone():
                assert "new"
        else:
            def test_gone():
                assert "old"
        """, "test_gone")
    assert "assert" not in sealed.text
    assert sealed.text.count("pass") == 2


def test_a_test_that_cannot_be_located_seals_the_whole_file():
    source = "class TestA(Base):\n    pass\n"
    assert strip(source, "TestA::test_inherited").text is None
    assert strip("def broken(:\n", "test_x").text is None


def test_seal_files_by_kind():
    files = {"tests/test_a.py": b"def test_x():\n    pass\ndef test_y():\n    pass\n", "README.rst": b">>> 1\n1\n",
             "src/m.py": b'def f():\n    """>>> f()"""\n'}
    sealed = seal_files(files, ["tests/test_a.py::test_x", "README.rst::README.rst", "src/m.py::m.f", "gone.py::test_z"],
                        protected=["src/m.py"])
    assert set(sealed) == {"tests/test_a.py", "README.rst"}
    assert sealed["README.rst"].text is None
    assert sealed["tests/test_a.py"].text == "def test_y():\n    pass\n"


def test_leftover_files_and_named_data_go_entirely():
    files = {"pkg.egg-info/PKG-INFO": b">>> f()\n", "src/pkg.egg-info/SOURCES.txt": b"", "tests/test_a.py.orig": b"def test_x(): pass\n",
             ".coverage": b"", "tests/data/case.json": b"{}", "tests/test_a.py": b"def test_y():\n    pass\n", "pkg/original.py": b"",
             "docs/info.rst": b""}
    sealed = seal_files(files, [], whole=["tests/data/case.json", "tests/data/absent.json"])
    assert set(sealed) == {"pkg.egg-info/PKG-INFO", "src/pkg.egg-info/SOURCES.txt", "tests/test_a.py.orig", ".coverage", "tests/data/case.json"}
    assert all(file.text is None for file in sealed.values())


def test_imports_between_test_files():
    names = imported_names(["from .helper import *\nfrom tests.core import check, Tool as T\n", "import os\n", "def broken(:\n"])
    assert names == {"helper.*", "check", "Tool"}
    helper = b"def check():\n    assert 'rule'\n\ndef test_x():\n    check()\n"
    kept = seal_files({"tests/helper.py": helper, "tests/test_a.py": b"from .helper import *\n"}, ["tests/helper.py::test_x"])
    alone = seal_files({"tests/helper.py": helper}, ["tests/helper.py::test_x"])
    assert "rule" in kept["tests/helper.py"].text and "rule" not in alone["tests/helper.py"].text


def test_originals_survive_packing_and_are_not_searchable():
    files = {"tests/test_a.py": "def test_é():\n    assert 1\r\n".encode() * 50}
    packed = pack(files)
    assert unpack(packed) == files
    assert "test_" not in packed["tests/test_a.py"]


def test_a_copy_in_a_helper_module_is_removed_too():
    # `from .helper import *` would bring the failing test back, and the agent could read it there.
    files = {"tests/test_a.py": b"from .helper import *\n\ndef test_x():\n    assert 1\n",
             "tests/helper.py": b"def test_x():\n    assert 'answer'\n\ndef tool():\n    return 1\n",
             "tests/test_b.py": b"def test_x():\n    assert 'another test of that name'\n", "pkg.py": b"def test_x():\n    pass\n"}
    sealed = seal_files(files, ["tests/test_a.py::test_x"], protected=["pkg.py"], collected=["tests/test_a.py", "tests/test_b.py"])
    assert set(sealed) == {"tests/test_a.py", "tests/helper.py"}
    assert sealed["tests/helper.py"].text.strip() == "def tool():\n    return 1"
