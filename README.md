# Cuban Address Parser

> A deep learning system for syntactic parsing and normalization of Cuban postal addresses using multi-view BiLSTM neural networks.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

Cuban postal addresses present a unique challenge for natural language processing. Unlike standardized addressing systems in other countries, Cuban addresses are:

- **Non-standard**: No fixed format or ordering of components
- **Noisy**: Frequent misspellings, abbreviations, and inconsistent prefixes (e.g., "calle"/"CALL"/"ave."/"Ave")
- **Complex**: Multiple address types (street intersections, buildings, distance-based routes)
- **Spanish-specific**: Require accent normalization and Spanish-language misspelling simulation

This project implements a **multi-view Bidirectional LSTM** architecture inspired by [DeepParse](https://github.com/GRAAL-Research/deeparse), specifically adapted for Cuban Spanish addressing conventions with three distinct parsing schemas.

---

## Architecture

### Model: DeepParserModel (Multi-View BiLSTM)

```
┌─────────────────────┐  ┌─────────────────────┐  ┌─────────────────────┐
│  Character Stream    │  │  Trigram Stream      │  │  Word Stream         │
│  TextVectorization   │  │  TextVectorization   │  │  TextVectorization   │
│       ↓              │  │       ↓              │  │       ↓              │
│  Embedding (128d)    │  │  Embedding (128d)    │  │  Embedding (64d)     │
│       ↓              │  │       ↓              │  │       ↓              │
│  BiLSTM (32 units)   │  │  BiLSTM (32 units)   │  │                      │
└────────┬────────────┘  └────────┬────────────┘  └────────┬────────────┘
         └──────────┬─────────────┘                         │
                    │                                       │
              Concatenate                                   │
                    │                                       │
              BiLSTM (max_len_word)                         │
                    │                                       │
              Projection Layer                              │
                    │                                       │
                    └──────────┬────────────────────────────┘
                               │
                         Concatenate
                               │
                         BiLSTM (30 units)
                               │
                         Dense (n_tags, softmax)
```

The model processes each address through three parallel views (character-level, trigram-level, word-level), combines them via a projection layer, and produces a sequence of tag probabilities for each word.

---

## Address Schemas

The system supports three distinct Cuban address formats:

### Schema One — Intersection Addresses
> Addresses defined by a main street and side streets

```
Input:  "calle 30 959 entre avenida 26 y 47 Plaza de la Revolucion La Habana"
Output: principal_street: [30, 959]
        first_side_street: [26]
        second_side_street: [47]
        building: []
        apartment: []
        locality: [Plaza, de, la, Revolucion]
        municipality: []
        province: [La, Habana]
```

**Tags**: `principal_street`, `first_side_street`, `second_side_street`, `building`, `apartment`, `locality`, `municipality`, `province`, `rw`, `padding`

### Schema Two — Building Addresses
> Addresses defined by building number and optional apartment

```
Input:  "Edificio 456 Apto 12 Alamar Zona 7 Habana del Este La Habana"
Output: building: [456]
        apartment: [12]
        locality: [Alamar, Zona, 7]
        municipality: [Habana, del, Este]
        province: [La, Habana]
```

**Tags**: `building`, `apartment`, `locality`, `municipality`, `province`, `rw`, `padding`

### Schema Three — Distance/Route Addresses
> Addresses defined by road + kilometer distance from a reference point

```
Input:  "Carretera central Km 250 Santa Cruz San Jose de las Lajas Mayabeque"
Output: principal_street: [Carretera, central]
        distance: [250]
        interesting_place: [Santa, Cruz]
        locality: [San, Jose, de, las, Lajas]
        municipality: []
        province: [Mayabeque]
```

**Tags**: `principal_street`, `distance`, `interesting_place`, `locality`, `municipality`, `province`, `rw`, `padding`

---

## Data Augmentation Pipeline

The noise generation system creates realistic synthetic training data from a corpus of real Cuban address components:

| Noise Type | Description | Probability |
|---|---|---|
| **Prefix injection** | Randomly adds reserved word prefixes ("calle", "edificio", "Km", etc.) | Configurable |
| **Component permutation** | Reorders address components randomly | 10–50% |
| **Spelling errors** | Character duplication, omission, or similar-character substitution (a↔e, o↔u, s↔z, b↔v, m↔n) | 35% per word |
| **DPA omission** | Probabilistically drops locality (4%), municipality (2%), or province (4%) | 2–4% |
| **Conjunction variation** | Alternates "y", "e", "&" between side streets | Random |
| **Prefix variation** | Varies "entre"/"e/"/"%"/"E\" between street notations | Random |

---

## Project Structure

```
src/
├── parser/
│   ├── address_parser.py              # Main façade for parsing addresses
│   ├── neural_networks/
│   │   ├── neural_parser.py           # Abstract base class for neural parsers
│   │   ├── deep_parser_model.py       # Multi-view BiLSTM model (primary)
│   │   └── lstm_cnn_model.py          # LSTM-CNN hybrid model (experimental)
│   └── tools/
│       ├── address_cleaner.py         # Text normalization (accent removal, etc.)
│       ├── address_scheme_one.py      # Intersection address data class
│       ├── address_scheme_two.py      # Building address data class
│       ├── address_scheme_three.py    # Distance address data class
│       ├── decoder.py                 # Probability matrix → structured address
│       └── neural_parser_manage.py    # Save/load trained models
├── noise_generator/
│   ├── noise_generator.py             # Base class for schema one noise
│   ├── generator_other_schema.py      # Base class for schema two/three noise
│   ├── scheme_one_noise_generator.py  # Intersection address noise generator
│   ├── scheme_two_noise_generator.py  # Building address noise generator
│   ├── scheme_three_noise_generator.py # Distance address noise generator
│   ├── address_noise_generator.py     # Unified generator for schemas 2 & 3
│   ├── address_data_set.py            # DataSet value object
│   └── tools/
│       ├── data_set_adapter.py        # DataFrame → DataSet adapter
│       └── data_set_manage.py         # Pickle-based DataSet persistence
├── utils/
│   ├── lookup.py                      # Prefix/reserved word lookup lists
│   ├── correct_prefix.py              # Standard prefix lists for models 2 & 3
│   ├── address_list.py                # Hand-labeled evaluation addresses
│   ├── compare_results.py             # Evaluation metrics for schema one
│   └── model_tester.py               # Evaluation metrics for schemas 2 & 3
assets/
└── default_corpus/
    ├── model_type_one/                # Corpus for intersection addresses
    ├── model_type_two/                # Corpus for building addresses
    └── model_type_three/              # Corpus for distance addresses
examples/
├── scheme_one/                        # Training/prediction examples
├── schema_two/                        # Training/prediction examples
└── schema_three/                      # Training/prediction examples
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- TensorFlow 2.15+

### Installation

```bash
git clone https://github.com/faguilarc/cuban-address-parser.git
cd cuban-address-parser
pip install -r requirements.txt
```

### Quick Start

```python
from src.parser.neural_networks.deep_parser_model import DeepParserModel
from src.parser.tools.address_cleaner import AddressCleaner
from src.parser.address_parser import AddressParser
from src.parser.tools.decoder import Decoder
from src.parser.tools.neural_parser_manage import NeuralParserManage

# Load a trained model
model = NeuralParserManage.load_neural_parser(
    route='assets/trained_models/model_type_one',
    name='model_pretrained'
)

# Create parser with decoder
decoder = Decoder(model.data.get_id_to_category(), model.cleaner_method)
parser = AddressParser(model, decoder)

# Parse addresses
addresses = ["calle 30 959 entre avenida 26 y 47 Plaza de la Revolucion La Habana"]
results = parser.process_address(addresses)

for address in results:
    print(address)
```

### Training a New Model

```python
import pandas as pd
from src.noise_generator.scheme_one_noise_generator import SchemeOneNoiseGenerator
from src.noise_generator.tools.data_set_adapter import DataSetAdapter
from src.parser.neural_networks.deep_parser_model import DeepParserModel, DeepParserConfig
from src.parser.tools.address_cleaner import AddressCleaner

# Load corpus
corpus = pd.read_excel('assets/default_corpus/model_type_one/corpus_190000.xlsx')

# Generate noisy training data
generator = SchemeOneNoiseGenerator()
data = generator.generate_noise(corpus, address_amount=20000)

# Create dataset
dataset = DataSetAdapter.adapt(data, training_percentage=0.80, validation_percentage=0.05, testing_percentage=0.15)

# Configure and train model
config = DeepParserConfig(
    output_emb_char=128, output_emb_trigram=128, output_emb_word=64,
    units_char_blstm=32, units_trigram_blstm=32, units_word_blstm=30,
    dropout_char_blstm=0, dropout_trigram_blstm=0,
    rdropout_char_blstm=0, rdropout_trigram_blstm=0,
    dropout_char_trigram_blstm=0.3, rdropout_char_trigram_blstm=0,
    dropout_char_trigram_word_blstm=0.4, rdropout_char_trigram_word_blstm=0,
    learning_rate=0.005
)

model = DeepParserModel(dataset, cleaner_method=AddressCleaner.cleaner_method(), config=config)
model.train(batch_size=1000, epochs=20)
```

---

## Evaluation

The system includes evaluation tools for measuring per-component accuracy:

```python
from src.utils.compare_results import calculate_results
from src.utils.model_tester import calculate_results_two, calculate_results_three

# Evaluate schema one
results = calculate_results(y_predict, y_real)
# Returns: {'accuracy': ..., 'precision': ..., 'recall': ..., 'amount_parsing_correct_address': ...}
```

---

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{cuban-address-parser,
  author = {Aguilar, Frank},
  title = {Cuban Address Parser: A Deep Learning System for Syntactic Parsing of Cuban Postal Addresses},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/faguilarc/cuban-address-parser}
}
```

## References

- DeepParse: [https://github.com/GRAAL-Research/deeparse](https://github.com/GRAAL-Research/deeparse)
- Named Entity Recognition with BiLSTM models
- Cuban address standardization and geocoding

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
