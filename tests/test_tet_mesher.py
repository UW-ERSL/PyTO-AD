"""TetMesher meshes a closed STL with the installed tetgen (whose tetrahedralize return value changed in 0.8)."""
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
pytest.importorskip("tetgen")


def test_box_stl_is_meshed(tmp_path):
    from pyto.core.tet_mesher import TetMesher
    stl = tmp_path / "box.stl"
    pv.Box(bounds=(0, 0.2, 0, 0.1, 0, 0.05)).triangulate().save(stl)
    tm = TetMesher()
    tm.createTetMeshFromSTLFile(str(stl), nElemsDesired=500)
    assert tm.node_xyz.shape[1] == 3 and len(tm.node_xyz) > 8
    assert np.allclose(tm.node_xyz.min(0), 0) and np.allclose(tm.node_xyz.max(0), (0.2, 0.1, 0.05))
