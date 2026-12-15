import torch
from head_jlens_tracing.jlens.parity import edit, correct


def test_coordinate_swap():
    rng = torch.Generator().manual_seed(7)
    h = torch.randn(4,9,16,generator=rng,dtype=torch.double)
    g = torch.randn(4,2,16,generator=rng,dtype=torch.double)
    delta = edit(h,g,"unit")
    torch.testing.assert_close(delta,edit(h,g,"reflection"))
    torch.testing.assert_close(edit(h+delta,g,"unit"),-delta)
    inv = torch.linalg.pinv(g)
    torch.testing.assert_close((h+edit(h,g,"raw"))@inv,(h@inv).flip(-1))
    assert not torch.allclose(delta,edit(h,g,"old"))
    assert correct(" Paris.\n","Paris")
    assert not correct("Paris or London","Paris")
