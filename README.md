Attention-based End-to-End Speech-to-Text Deep Neural Network

This repository contains the implementation of a sequence-to-sequence Speech Transformer model designed to transcribe speech recordings into alphabetically spelled word sequences. This project was developed as Homework 4 Part 2 for the 11-785: Introduction to Deep Learning (Fall 2024) course. For comprehensive theoretical background, implementation details, and pseudocode, please refer to the HW4P2_Writeup.pdf file provided in this repository.

Architecture Overview

The model utilizes an encoder-decoder Transformer architecture to handle the lack of direct correspondence between input audio lengths and output text lengths.

Transformer Encoder: Processes 80-dimensional filter bank (FBank) spectral vectors to extract contextual embeddings. It utilizes Positional Encoding, Layer Normalization, Multi-Head Self-Attention, and Feed-Forward Networks (FFNs).

Transformer Decoder: Autoregressively generates character sequences using the encoder's output and shifted target inputs. It features Positional Encoding, Masked Multi-Head Self-Attention (using a lookahead/causal mask), Multi-Head Cross-Attention, and FFNs.

Attention Mechanisms: The model relies heavily on self-attention within both the encoder and decoder, and cross-attention where the decoder focuses on specific parts of the encoder's generated representations.

Datasets

The project uses the LibriSpeech dataset, which can be downloaded via the provided Kaggle competition link.

Train Data (train-clean-100): The primary training dataset containing sequences of audio feature vectors (fbank folder) and their corresponding transcriptions (text folder).

Text-for-LM (text-for-LM): A large, text-only dataset used optionally to pre-train the Transformer Decoder as a language model.

Validation Data (dev-clean): Contains both filterbank features and transcripts strictly for model validation and tuning.

Test Data (test-clean): Contains only filterbank features. The model must transcribe these utterances and format the results into a submission.csv file for evaluation.

Training and Inference

Training Strategies: The model uses teacher forcing, feeding the true previous output as input for the next step. The setup supports multiple loss functions, including Cross-Entropy (CE), Connectionist Temporal Classification (CTC), and Negative Log Likelihood (NLL). Pre-training the decoder as a language model before training the full Transformer is highly recommended.

Decoding/Inference: During inference, the decoder operates as an auto-regressive network. The repository supports:

Greedy Search: Selects the character with the highest probability at each time step.

Beam Search: Maintains a fixed number of candidate sequences (beam width) to find the most likely overall output sequence.

Evaluation Metrics

Model performance is evaluated on the transcriptions generated from the test set using the following metrics:

Character Error Rate (CER): The primary metric for evaluation. It calculates the number of character substitutions, deletions, and insertions divided by the total characters in the reference transcription.

Word Error Rate (WER): Measures the average number of word-level errors per reference transcription.

Levenshtein Distance (LD): Computes the minimum number of single-character edits required to change the predicted sequence into the reference sequence.
