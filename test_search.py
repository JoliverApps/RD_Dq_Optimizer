"""Regression checks for the two coordinates of the fixed-reference optimizer."""
import unittest

import numpy as np
from matplotlib.figure import Figure

import rd_eqd2_optimizer as app

ROWS = app.PROSTATE_SET["prescriptions"]


class SearchTests(unittest.TestCase):
    def test_signed_parameterization(self):
        for ab in (1.5, 10.):
            r = np.array([-4., -.2, 0., .1, .85, .999])
            q = app._as_q(ab, r, "r")
            recovered, s = app.rd_parameters(ab, q)
            np.testing.assert_allclose(recovered, r)
            mask = r != 0
            np.testing.assert_allclose(2*(1-r[mask])/(r[mask]*s[mask]), ab*np.sign(r[mask]))
            np.testing.assert_allclose(app.evaluate(ab,[0.],ROWS)[0],[p.total_gy for p in ROWS])

    def test_coordinates_and_solvers(self):
        for obj in ("range","sse"):
            for solver in app.SOLVERS:
                for coord,limits in (("dq",(-1,10,.1)),("r",(-.2,.98,.01))):
                    fit = app.analyze(1.5,*limits,ROWS,method=obj,coordinate=coord,solver=solver)
                    self.assertEqual(fit["ab"],1.5)
                    self.assertIn(0.,fit["search_nodes"])
                    self.assertEqual(fit["search_nodes"][0],limits[0])
                    self.assertEqual(fit["search_nodes"][-1],limits[1])
                    if solver=="grid":
                        np.testing.assert_array_equal(fit["search_nodes"],app.grid_values(*limits))
                    elif obj=="sse":
                        self.assertAlmostEqual(fit["q"][fit["idx"]],3.48327,places=4)
                    ax = Figure().subplots()
                    app.draw_range_plot(ax,fit)
                    np.testing.assert_allclose(ax.lines[0].get_xdata(), fit["search_nodes"])

    def test_refits(self):
        for solver in app.SOLVERS:
            fit = app.analyze(1.5,0.,.98,.02,ROWS,coordinate="r",solver=solver)
            detail = app.build_analysis(dict(result=fit))
            mc = app.run_prescription_simulation(detail,6,seed=5,full_distribution=True)
            self.assertEqual(mc["solver"],solver)
            self.assertEqual(mc["coordinate"],"r")
            simulated, _ = app._random_prescription_generator(ROWS,5)
            D,n = simulated()
            rows = [(str(i),u,k) for i,(u,k) in enumerate(zip(D,n,strict=True))]
            direct = app.analyze(1.5,0.,.98,.02,rows,coordinate="r",solver=solver)
            self.assertAlmostEqual(direct["sample_sd"][direct["idx"]],mc["simulated_SDs_Gy"][0])
            robust = app.run_robustness(detail)
            check = app.analyze(1.5,0.,.98,.02,ROWS[1:],coordinate="r",solver=solver)
            self.assertAlmostEqual(robust["leave_one_out"][0]["D_q_Gy"],check["q"][check["idx"]])

    def test_validation(self):
        for bad in (dict(method="sd"),dict(coordinate="r"),dict(solver="unknown")):
            with self.assertRaises(ValueError):
                app.analyze(1.5,0.,1.,.01,ROWS,**bad)


if __name__ == "__main__":
    unittest.main()
