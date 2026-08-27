# Product Price Prediction Pipeline

```mermaid
flowchart TD
    A[Load dataset] --> B[Load items]
    B --> C[Split train val test]
    C --> D[Baseline average]
    C --> E[Feature model]
    C --> F[Text model]
    D --> G[Evaluate]
    E --> G
    F --> G

    E --> H[Linear Regression]
    F --> I[Count Vectorizer]
```

### Code hints
- `Item.from_hub(dataset)`
- `training_average = sum(training_prices) / len(training_prices)`
- `def get_features(item):`
- `model.fit(X_train, y_train)`
- `vectorizer = CountVectorizer(max_features=2000, stop_words='english')`
- `regressor.fit(X, prices)`
- `evaluate(natural_language_linear_regression_pricer, test)`

## What this pipeline does
- Loads the Amazon Appliances dataset.
- Splits it into train, validation, and test sets.
- Builds a baseline using the average price.
- Uses metadata like weight and text length to create a basic regression model.
- Uses product text with `CountVectorizer` to build a text-based price model.
- Evaluates both approaches on the test set.
