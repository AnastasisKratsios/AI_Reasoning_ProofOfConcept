"""Verify checkpoint reproduction and inspect trained hidden activations."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from triangle_nn import load_trained


def main():
    torch.set_num_threads(1)
    checkpoints=[]; activations=[]
    for directory in [Path("results"),Path("calibrated_results")]:
        for path in sorted((directory/"checkpoints").glob("*.pt")):
            model,meta=load_trained(path)
            data=np.load(directory/"datasets"/f"k{meta['k']}_q{meta['q']}.npz")
            with torch.no_grad():
                prediction=model(torch.from_numpy(data["test_x"][:1024])).numpy()
            saved=np.load(directory/"predictions"/f"{path.stem}.npz")["heldout_grid"][:1024]
            np.testing.assert_array_equal(prediction,saved)
            assert model.parameter_count==meta["parameter_count"]
            checkpoints.append({"file":str(path),"matching_predictions":len(saved),"maximum_difference":0.})
            x=torch.from_numpy(data["train_x"][:256])
            with torch.no_grad():
                for layer_number,layer in enumerate(model.layers[:-1]):
                    x=torch.relu(layer(x))
                    std=x.std(0)
                    activations.append({"run":directory.name,"checkpoint":path.stem,"k":meta["k"],"task":meta["task"],
                        "multiplier":meta["multiplier"],"seed":meta["seed"],"hidden_layer":layer_number+1,
                        "width":x.shape[-1],"zero_neurons_on_256_train_inputs":int((x.amax(0)==0).sum()),
                        "constant_neurons_on_256_train_inputs":int((std<=1e-6).sum()),"maximum_neuron_std":float(std.max())})
    Path("checkpoint_audit.json").write_text(json.dumps(checkpoints,indent=2))
    pd.DataFrame(activations).to_csv("activation_audit.csv",index=False)
    print(f"Verified {len(checkpoints)} checkpoints; saved hidden-activation diagnostics.")


if __name__=="__main__":main()
