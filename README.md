CIFAR-100 Classification with CNN in PyTorch
This project implements a Convolutional Neural Network (CNN) for image classification on the CIFAR-100 dataset using PyTorch.

📋 Project Overview
The goal of this project is to classify images from the CIFAR-100 dataset into 100 different categories using a custom CNN architecture. The model is trained from scratch with various regularization techniques to prevent overfitting.

🏗️ Model Architecture
The CNN model consists of the following layers:

Input: Grayscale images (1 × 32 × 32)

Convolutional Layers:

Conv2d(1, 256) → ReLU → BatchNorm → Dropout → MaxPool

Conv2d(256, 512) → ReLU → BatchNorm → Dropout → MaxPool

Conv2d(512, 128) → ReLU → BatchNorm → Dropout → MaxPool

Fully Connected Layer: Linear(128, 100)

Output: 100 classes (CIFAR-100 categories)

🛠️ Technical Details
Dependencies
python
torch
torchvision
numpy
opencv-python
matplotlib
scikit-learn
Hyperparameters
Epochs: 100

Batch Size: 16

Learning Rate: 0.001

Optimizer: Adam

Loss Function: CrossEntropyLoss

Device: CUDA (GPU accelerated)

Regularization Techniques
Batch Normalization: After each convolutional layer

Dropout: Probability of 0.2 after each block

Weight Decay: L2 regularization (optional)

Learning Rate Scheduling: ReduceLROnPlateau (optional)

📊 Dataset
Dataset: CIFAR-100

Total Samples: 60,000 images (50,000 train + 10,000 test)

Split: 80% training, 20% validation

Image Size: 32 × 32 pixels

Channels: Converted to grayscale (1 channel)

Normalization: Pixel values scaled to [0, 1]

🚀 Usage
Training
python
# Run the notebook cells sequentially
CFAR100-CNN.ipynb
The training process includes:

Real-time loss and accuracy monitoring

Validation after each epoch

Automatic saving of best weights based on validation performance

Progress tracking with epoch statistics

Output Files
cifar100_best_weight.pth: Saved model weights with best performance

📈 Performance Metrics
The model tracks and reports:

Training Loss & Accuracy

Validation Loss & Accuracy

Best epoch selection based on combined criteria:

Lowest training loss

Highest validation accuracy

🔧 Customization
Modify Hyperparameters
python
# In the hyperparameters cell
epochs = 150
batch_size = 32
learning_rate = 0.0005
Add Regularization
python
# Add weight decay to optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

# Add learning rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
🎯 Features
✅ Data loading and preprocessing pipeline

✅ Custom dataset class for PyTorch compatibility

✅ CNN model with batch normalization and dropout

✅ Training loop with validation

✅ Model checkpointing

✅ Progress monitoring and visualization

✅ GPU acceleration support

📝 Notes
The model uses grayscale conversion for computational efficiency

Early stopping can be implemented by monitoring validation loss

Data augmentation can be added to improve generalization

The current architecture can be extended with more layers for better performance

🤝 Contributing
Feel free to fork this project and submit pull requests for:

Additional regularization techniques

Different architecture designs

Data augmentation methods

Performance optimizations

📄 License
This project is open source and available under the MIT License.

Note: For best results, ensure you have a CUDA-compatible GPU for accelerated training. The model will fall back to CPU if CUDA is not available.
