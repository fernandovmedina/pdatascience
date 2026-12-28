# Architecture

The project has two halves: a notebook that trains the model once, and an API
that answers with it.

```mermaid
flowchart LR
  subgraph training["Training, data_cleaner.ipynb"]
    csv[("UK used cars<br/>CSV")]
    clean["Clean, encode<br/>and scale"]
    label["Label by rules<br/>age, mileage, engine"]
    compare["Compare 6 models"]
  end

  pkl[("model.pkl<br/>Random Forest")]

  subgraph serving["Serving"]
    form["Astro page<br/>car details form"]
    api["FastAPI<br/>POST /predict"]
    prep["Same encoding,<br/>approximate scaling"]
  end

  csv --> clean --> label --> compare --> pkl
  pkl -->|loaded at start| api
  form -->|JSON| api
  api --> prep
  prep -->|features| api
  api -->|recommended or not| form
```

## Main decisions

- Model as a file. The notebook saves the chosen model with joblib. The API
  loads it once, when it starts.
- Preparation repeated by hand. main.py copies the encoding of the
  notebook, but its scaling values are rounded constants. Saving the fitted
  scaler with the model would keep both equal.
- What the accuracy means. The label comes from a rule on age, mileage and
  engine size, which are also inputs. The near-perfect accuracy shows that the
  model learned the rule, not that it can judge the market.
