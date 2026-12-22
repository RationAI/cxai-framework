# Recorded concept explanations

These are the data files for the [interactive demo](https://raw.githack.com/RationAI/cxai-framework/refs/heads/demo/agent-explanations/docs/index.html#demo/imagenet/resnet50/ice/0). The [source and reproduction instructions](https://github.com/RationAI/cxai-framework/blob/demo/agent-explanations/docs/live-inference.md) live separately. No checkpoints are needed for replay.

Each gzip-compressed JSON record contains the original method output and its extension for the input and model named in the file. The original combines the listed shared fields of the extension with the fields in `original`. The two versions explain the same winning logit. Images show the classifier crop. These examples were selected to compare behavior, so they cannot estimate accuracy.

The observer receives the marked input without a class or concept name. Image names come from a separate call on three high-response patches. GPT-2 feature names use token contexts from other LAMBADA passages at the same layer. The namer and observer can be mistaken. Supplied concept labels and unnamed feature IDs are distinguished from generated names. Inspect the raw evidence before interpreting an agent's description.

Image examples use [ImageNet samples](https://github.com/EliSchwartz/imagenet-sample-images) for object and scene predictions, [ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2) patches for naming, [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) and [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/). Text examples use [LAMBADA](https://huggingface.co/datasets/EleutherAI/lambada_openai). Third-party materials retain their respective rights.
