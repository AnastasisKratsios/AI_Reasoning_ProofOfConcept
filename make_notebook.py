"""Generate a notebook with executed examples and the saved comparison figure."""
import base64
import contextlib
import io
import json
from pathlib import Path


def main():
    cells=[]; state={}; number=0
    def md(source):
        cells.append({"cell_type":"markdown","id":f"cell{len(cells)}","metadata":{},"source":source.splitlines(keepends=True)})
    def code(source,figure=None):
        nonlocal number
        number+=1
        outputs=[]
        if figure is None:
            capture=io.StringIO()
            with contextlib.redirect_stdout(capture):exec(compile(source,"<notebook>","exec"),state)
            if capture.getvalue():outputs.append({"output_type":"stream","name":"stdout","text":capture.getvalue().splitlines(keepends=True)})
        else:
            outputs.append({"output_type":"display_data","data":{"image/png":base64.b64encode(Path(figure).read_bytes()).decode(),"text/plain":["<saved benchmark figure>"]},"metadata":{}})
        cells.append({"cell_type":"code","id":f"cell{len(cells)}","metadata":{},"execution_count":number,"source":source.splitlines(keepends=True),"outputs":outputs})
    md("# Constructed NAR and Adam-trained MLPs\n\n"
       "The exact detector implements the paper's finite-grid corollary. The counter replaces the OR tree with a sum of triangle indicators. "
       "The 1× and 5× baselines have the same hidden shapes as their corresponding exact network.\n\n"
       "Run this notebook from the extracted project directory. Checkpoints and data are already supplied; no training is needed to inspect them.")
    code("from pathlib import Path\nimport numpy as np\nimport pandas as pd\nimport torch\n"
         "from triangle_nn import ExactTriangleMLP, load_trained, triangle_counts\n"
         "from triangle_nn.data import diagnostic_graphs, graph_to_scores\n"
         "torch.set_num_threads(1)\nRESULTS = Path('calibrated_results')\n"
         "k, q = 6, 4\ndetector = ExactTriangleMLP(k, q, 'detect')\ncounter = ExactTriangleMLP(k, q, 'count')\n"
         "print(detector.architecture())\nprint(counter.architecture())")
    md("## Several concrete graph inputs\n\nScores lie on the q=4 grid. Ground truth is computed independently by integer matrix multiplication, using tr(A³)/6.")
    code("names, bits = diagnostic_graphs(k)\nx = graph_to_scores(bits, q, np.random.default_rng(501))\n"
         "truth = triangle_counts(x, k)\nwith torch.no_grad():\n    nar_count = counter(torch.from_numpy(x)).numpy()\n"
         "    nar_detect = detector(torch.from_numpy(x)).numpy()\n"
         "np.testing.assert_array_equal(nar_count, truth)\nnp.testing.assert_array_equal(nar_detect, truth > 0)\n"
         "comparison = pd.DataFrame({'graph': names, 'true count': truth, 'NAR count': nar_count, 'NAR detect': nar_detect})\n"
         "for budget in [1, 5]:\n    model, metadata = load_trained(RESULTS / 'checkpoints' / f'k{k}_count_{budget}x_seed17.pt')\n"
         "    with torch.no_grad():\n        comparison[f'MLP {budget}x count'] = model(torch.from_numpy(x)).numpy()\n"
         "print(comparison.to_string(index=False))")
    md("## The requested 30 graphs per k\n\nRelative count error is Σ|prediction−truth|/Σtruth over the 30 graphs, and the relative-accuracy score is 100(1−error). "
       "Individual zero-count graphs remain in the numerator. This score is different from the proportion of exactly correct counts. "
       "All models see the same 30 unique held-out graph topologies; 15 are triangle-free and 15 contain triangles. "
       "MLP curves average the metrics of three independent trained seeds, not an ensemble of predictions.")
    code("table = pd.read_csv('relative_results/relative_accuracy_table.csv')\n"
         "columns = ['k', 'graphs', 'NAR relative accuracy (%)', 'MLP 1x relative accuracy (%)', 'MLP 5x relative accuracy (%)']\n"
         "print(table[columns].round(2).to_string(index=False))")
    code("from IPython.display import Image, display\ndisplay(Image(filename='relative_results/relative_errors_30_graphs.png'))",
         figure="relative_results/relative_errors_30_graphs.png")
    md("## Inspect every input and prediction\n\nThe CSV includes all training seeds separately. Inputs are also available as NumPy arrays.")
    code("predictions = pd.read_csv('relative_results/per_graph_predictions.csv')\n"
         "print(predictions[(predictions.k == 6) & (predictions.task == 'count')].head(12).to_string(index=False))\n"
         "sample = np.load('relative_results/graphs_k6.npz')\nprint('Sample shape:', sample['x'].shape)\n"
         "print('True counts:', sample['triangle_count'])")
    md("## Export as ordinary dense Linear/ReLU layers\n\nThe dense export allocates structural zeros. Count nonzero coefficients to match the paper's complexity measure.")
    code("dense = detector.to_dense()\nwith torch.no_grad():\n    torch.testing.assert_close(dense(torch.from_numpy(x)).squeeze(-1), detector(torch.from_numpy(x)), rtol=0, atol=0)\n"
         "print('Stored sparse coefficients:', detector.parameter_count)\n"
         "print('Dense nonzero coefficients:', sum(torch.count_nonzero(p).item() for p in dense.parameters()))")
    md("## Reproduce the full experiment\n\n```bash\npython -m unittest discover -s tests -v\n"
       "python benchmark.py --out rerun\npython make_report.py --results rerun\n"
       "python relative_comparison.py --results rerun --out rerun_relative\n```\n\n"
       "The original Kaiming pilot is retained in `results/`; the calibrated run is in `calibrated_results/`. "
       "Calibration uses training inputs without labels. These small synthetic experiments do not prove a limit on Adam. "
       "Grid exactness does not apply to arbitrary between-grid inputs; the count model is a sum-readout extension of the detection corollary.")
    notebook={"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
              "language_info":{"name":"python","version":"3.12"}},"cells":cells}
    Path("triangle_demo.ipynb").write_text(json.dumps(notebook,indent=1))
    print(f"Notebook created; {number-1} numerical code cells executed, 1 saved image embedded.")


if __name__=="__main__":main()
