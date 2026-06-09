"""Train both bundled demos and run a couple of predictions."""

from __future__ import annotations

from automl import (
    load_bundled_classification,
    load_bundled_regression,
    train,
)


def main() -> None:
    print("=== Classification demo ===")
    X, y = load_bundled_classification()
    model, result = train(X, y, test_size=0.25, random_state=0, verbose=True)
    for row in [
        {"age": 40, "income": 65000, "city": "boston", "education": "masters", "owns_car": "yes"},
        {"age": 22, "income": 28000, "city": "seattle", "education": "highschool", "owns_car": "no"},
    ]:
        pred = model.predict([row])[0]
        proba = model.predict_proba([row])[0]
        print(f"  {row} -> {pred} (proba={proba})")

    print("\n=== Regression demo ===")
    X, y = load_bundled_regression()
    model, result = train(X, y, test_size=0.25, random_state=0, verbose=True)
    for row in [
        {"square_feet": 2000, "bedrooms": 3, "bathrooms": 2, "age_years": 5, "neighborhood": "suburb", "has_garage": "yes"},
        {"square_feet": 1000, "bedrooms": 1, "bathrooms": 1, "age_years": 20, "neighborhood": "downtown", "has_garage": "no"},
    ]:
        pred = model.predict([row])[0]
        print(f"  {row} -> {pred:.0f}")


if __name__ == "__main__":
    main()
