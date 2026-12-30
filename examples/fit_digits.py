"""Fit ICE and MCD to the same digit classifier and compare recovery."""

from cxai_demos.training import train_digits

from cxai import evaluate, explain, guarantees
from cxai.methods import ICE, MCD


def main():
    run = train_digits(target=3)
    print(f"Test accuracy {run.accuracy:.1%} on {len(run.test)} digits")
    print(f"Explaining the logit for {run.target}")

    ice = ICE.fit(run.model, run.target_images, k=3, seed=13)
    mcd = MCD.fit(run.model, run.target_images, k=3, seed=13, max_cells=240)
    x = run.test[run.test_labels == run.target][0]

    for method in (ice, mcd):
        prediction = explain(method, x)
        errors = evaluate(method, run.test)
        print(f"\n{type(method).__name__} ({method.k} blocks)")
        print("Attributions", prediction["phi"].tolist())
        print(f"Model score       {prediction['f']:.4f}")
        print(f"Induced score     {prediction['f_A']:.4f}")
        print(f"Recovered score   {prediction['recovered']:.4f}")
        print("Original score recovery", guarantees(method)["exact_original_recovery"])
        print(f"Test RMSE against the original score   {errors['ARE_f']:.4g}")
        print(f"Test RMSE against the induced score    {errors['ARE_f_A']:.4g}")


if __name__ == "__main__":
    main()
