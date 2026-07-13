# Machine Learning Code Repository

This repository contains implementations of various machine learning algorithms, neural networks, and deep learning concepts from scratch and using popular frameworks like scikit-learn, TensorFlow, and PyTorch.

## Repository Structure

```
ML_codes/
├── data/
│   └── coffee_analysis.csv          # Dataset for coffee analysis
├── Linear Regression Implementations
├── Logistic Regression Implementations
├── Neural Networks
├── Decision Trees
├── Transformer Components
└── Model Evaluation and Selection
```

## Contents

### Linear Regression

**linearRegressionFinal.py**
- Implementation of univariate linear regression from scratch
- Cost function (Mean Squared Error) computation
- Gradient descent optimization
- Regularized linear regression with L2 regularization
- Gradient computation with regularization term
- Data visualization with matplotlib
- Cost vs iteration plotting

### Logistic Regression

**Logestic_Regession.py**
- Binary classification using logistic regression
- Sigmoid activation function implementation
- Binary cross-entropy cost function
- Gradient descent for logistic regression
- Regularized logistic regression (L2 regularization)
- Prediction function with threshold classification
- Gradient computation with regularization

**sklearnLOgesitic.py**
- Logistic regression using scikit-learn library
- Simplified implementation using sklearn's built-in functions

### Neural Networks with TensorFlow/Keras

**neuralTensorflow.py**
- Basic neural network layer implementation using TensorFlow
- Linear activation function
- Weight initialization and manipulation
- Forward propagation
- Prediction using trained weights
- Comparison between TensorFlow and NumPy implementations

**neuralTensorflowsigmoid.py**
- Neural network with sigmoid activation
- Implementation for binary classification tasks

**multiclassNN.py**
- Multi-class classification neural network
- Softmax activation function implementation
- Sparse categorical cross-entropy loss
- Comparison between softmax activation in output layer vs linear output with from_logits=True
- Model training on synthetic blob dataset
- Sequential model architecture with multiple hidden layers

**lab2_coffeeroasting_TF.py**
- Coffee roasting prediction model
- Binary classification example
- TensorFlow implementation

**scrachimplementationNNCFR.py**
- Neural network implementation from scratch
- Forward and backward propagation
- Custom gradient computation

**NumberDitectionmodel.py**
- Digit recognition using neural networks
- MNIST or custom digit dataset implementation
- Multi-class classification

### Decision Trees

**DecisintreeClassification.py**
- Decision tree classifier from scratch
- Entropy calculation for information gain
- Information gain computation
- Weighted entropy for split evaluation
- Feature selection based on information gain
- Split indices determination
- Cat/Dog classification example with features: ear shape, face shape, whiskers

**impfunctionsofdecisionTree.py**
- Important helper functions for decision trees
- Tree building utilities
- Prediction functions

**treeasignement.py**
- Decision tree assignment/practice problems
- Implementation exercises

### Model Evaluation and Selection

**Model_evaluation_and_selection.py**
- Train/validation/test split implementation
- Feature scaling using StandardScaler
- Polynomial feature engineering
- Cross-validation for model selection
- MSE (Mean Squared Error) computation
- Model comparison across different polynomial degrees
- Bias-variance tradeoff analysis
- Classification error computation
- Neural network model comparison
- Best model selection based on CV error
- Test set evaluation

**error_and_fittingfinal.py**
- Error analysis and model fitting
- Overfitting and underfitting detection
- Learning curves

**errorandmodelchoosing.py**
- Model selection strategies
- Error metrics comparison
- Hyperparameter tuning

### Transformer Components

**Self_attention.py**
- Single-head self-attention mechanism from scratch using PyTorch
- Key, Query, Value projection matrices
- Attention score computation with scaled dot-product
- Causal masking for autoregressive models
- Softmax normalization
- Weighted sum of values
- Implementation for sequence processing

**BEP_Tokenizer.py**
- Byte-Pair Encoding (BPE) tokenizer implementation
- Token merging algorithm
- Frequency-based pair selection
- Lexicographic tie-breaking
- Non-overlapping merge strategy
- Vocabulary building from corpus

**Position_Encoding.py**
- Positional encoding for transformer models
- Sinusoidal position encoding
- Even indices use sine function
- Odd indices use cosine function
- Fixed positional embeddings (not learned)
- Implementation using NumPy

### Multi-Feature Implementations

**multifeaturelinearreg.py**
- Multiple linear regression with multiple features
- Feature normalization
- Vectorized gradient descent
- Multiple variable cost function

**implab.py**
- Important laboratory functions
- Helper utilities for various ML tasks
- Common preprocessing functions

### Specialized Applications

**CodeforcesRatingChangePrediction.py**
- Codeforces rating prediction model
- Competitive programming rating analysis
- Custom application of ML algorithms

**First.py**
- Initial ML experiments and basic implementations
- Foundation code for learning

**temp.py**
- Temporary testing and experimentation file
- Scratch work and quick tests

## Data

**data/coffee_analysis.csv**
- Coffee dataset for analysis and modeling
- Used in classification and regression tasks
- Contains features related to coffee properties

## Key Concepts Implemented

### Supervised Learning
- Linear Regression (univariate and multivariate)
- Logistic Regression (binary and multi-class)
- Neural Networks (shallow and deep)
- Decision Trees

### Optimization
- Gradient Descent (batch)
- Regularization (L1, L2)
- Learning rate tuning
- Cost function minimization

### Model Evaluation
- Train/Validation/Test split
- Cross-validation
- Mean Squared Error (MSE)
- Classification error rate
- Confusion metrics

### Feature Engineering
- Polynomial features
- Feature scaling (standardization)
- Feature selection
- Dimensionality considerations

### Deep Learning Concepts
- Forward propagation
- Backpropagation
- Activation functions (sigmoid, ReLU, softmax, linear)
- Loss functions (MSE, binary cross-entropy, categorical cross-entropy)
- Neural network architectures

### Transformer Components
- Self-attention mechanism
- Positional encoding
- Tokenization (BPE)
- Sequence modeling

## Requirements

```
numpy
pandas
matplotlib
scikit-learn
tensorflow
keras
torch
torchtyping
```

## Usage

Each file can be run independently. Most files are self-contained implementations with example data or synthetic datasets.

Example:
```bash
python linearRegressionFinal.py
python Self_attention.py
python DecisintreeClassification.py
```

For files requiring external datasets, ensure the data files are in the correct directory structure.

## Learning Path

1. Start with linear regression implementations to understand basic optimization
2. Move to logistic regression for classification
3. Study neural networks with TensorFlow implementations
4. Explore decision trees for non-linear decision boundaries
5. Understand model evaluation and selection techniques
6. Dive into transformer components for modern NLP architectures

## Implementation Details

### From Scratch Implementations
- Cost functions manually computed
- Gradients derived mathematically
- Optimization loops explicitly written
- Educational focus on understanding fundamentals

### Library Implementations
- TensorFlow/Keras for neural networks
- scikit-learn for classical ML algorithms
- PyTorch for transformer components
- Production-ready and optimized

## Notes

- Code includes both educational implementations (from scratch) and practical implementations (using libraries)
- Extensive comments explain mathematical concepts and algorithm steps
- Visualization included where applicable for better understanding
- Some files contain course exercises and assignments
- Regular updates and improvements based on learning progress

## Excluded Folders

The following folders are not included in this repository:
- HousePricePrediction/ (separate project)
- Course File/ (course materials)
- keras-env-py311/ (virtual environment)

## Author

Shobhit Chandra

## License

This repository is for educational purposes.
