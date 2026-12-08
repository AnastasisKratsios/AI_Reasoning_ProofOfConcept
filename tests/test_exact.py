import unittest
from itertools import product
import numpy as np
import torch

from triangle_nn import ExactTriangleMLP, BudgetMatchedMLP, triangle_counts
from triangle_nn.data import graph_to_scores, make_dataset, topology_keys


class ExactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def compare(self,k,q,x):
        counts = triangle_counts(x,k)
        for task,target in [("detect",counts>0),("count",counts)]:
            net = ExactTriangleMLP(k,q,task)
            with torch.no_grad():
                for start in range(0,len(x),1024):
                    actual = net(torch.from_numpy(x[start:start+1024])).numpy()
                    np.testing.assert_array_equal(actual,target[start:start+1024])

    def test_all_boolean_graphs_through_six_vertices(self):
        for k in [3,4,5,6]:
            d = k*(k-1)//2
            x = ((np.arange(2**d,dtype=np.uint32)[:,None]>>np.arange(d))&1).astype(np.float32)
            self.compare(k,4,x)

    def test_exhaustive_small_real_grids(self):
        for k,q in [(3,1),(3,2),(3,3),(3,4),(4,1),(4,2)]:
            x = np.array(list(product(np.arange(2**q+1)/(2**q),repeat=k*(k-1)//2)),dtype=np.float32)
            self.compare(k,q,x)

    def test_threshold_endpoints_and_precision_sweep(self):
        rng=np.random.default_rng(100)
        bits=rng.random((512,45))<.3
        for q in [1,2,4,8,12,16,20]:
            for mode in ["grid","boundary"]:
                self.compare(10,q,graph_to_scores(bits,q,rng,mode))

    def test_parameter_bounds_grid_and_dense_export(self):
        for k in [3,4,6,8,10,12]:
            for q in [1,4,8]:
                for task in ["detect","count"]:
                    net=ExactTriangleMLP(k,q,task)
                    info=net.architecture()
                    self.assertEqual(net.parameter_count,net.nonzero_count)
                    self.assertLessEqual(net.parameter_count,info["theorem_bound"])
                    for p in net.parameters():
                        self.assertFalse(p.requires_grad)
                        self.assertTrue(torch.all(torch.abs(p)<=2**q))
                        self.assertTrue(torch.all(p*(2**q)==torch.round(p*(2**q))))
                    x=torch.randint(0,2**q+1,(8,net.input_dim)).float()/(2**q)
                    torch.testing.assert_close(net(x),net.to_dense()(x).squeeze(-1),rtol=0,atol=0)

    def test_trained_budgets_shapes_gradients_and_no_weight_sharing(self):
        for task in ["detect","count"]:
            exact=ExactTriangleMLP(6,4,task)
            for factor in [1,5]:
                model=BudgetMatchedMLP(exact,factor,123)
                self.assertEqual(model.parameter_count,factor*exact.parameter_count)
                self.assertEqual(model.hidden_widths,exact.hidden_widths)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
                model(torch.rand(8,15)).square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                self.assertTrue(all(a.data_ptr()!=b.data_ptr() for a,b in zip(model.parameters(),exact.parameters()) if a.numel() and b.numel()))

    def test_topology_disjoint_splits(self):
        datasets=[make_dataset(6,4,128,400+s,s) for s in range(3)]
        keys=[topology_keys(x) for x,c in datasets]
        for a,b in [(0,1),(0,2),(1,2)]:
            self.assertFalse(keys[a]&keys[b])
        for x,c in datasets:
            self.assertEqual(int(np.sum(c>0)),64)
            np.testing.assert_array_equal(c,triangle_counts(x,6))

    def test_outside_grid_is_not_an_exactness_claim(self):
        # k=3, q=2: all three scores .49 create a fractional value, not F=0.
        net=ExactTriangleMLP(3,2)
        value=float(net(torch.full((1,3),.49)).item())
        self.assertGreater(value,0)
        self.assertLess(value,1)


if __name__=="__main__":
    unittest.main()
