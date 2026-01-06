# Neural Graph Memory (NGM)

A biologically-inspired memory architecture for AI agents using graph-structured episodic memory.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

Neural Graph Memory (NGM) is a structured approach to long-term memory in multimodal AI agents, inspired by the paper "Neural Graph Memory: A Structured Approach to Long-Term Memory in Multimodal Agents" by Matthew Fisher (2025).

Unlike traditional flat memory systems or simple retrieval-augmented generation (RAG), NGM organizes memories as a dynamic graph where:
- **Nodes** represent episodic experiences with multimodal embeddings
- **Edges** capture temporal, semantic, and causal relationships
- **Updates** use Hebbian-style learning for memory consolidation
- **Retrieval** leverages graph traversal for associative recall

## Key Features

### 🧠 Biologically Inspired
- Hebbian learning rules for synaptic strengthening
- Temporal decay mimicking natural forgetting
- Episodic memory organization similar to hippocampal function
- Memory replay through graph traversal

### 🎭 Multimodal Fusion
- Unified representation across text, vision, audio, and metadata
- Cross-modal attention-based integration
- Modality-specific encoding with fusion layers

### 🔗 Graph-Based Structure
- Nodes: Episodic traces with rich embeddings
- Edges: Temporal adjacency, semantic similarity, learned associations
- Dynamic graph evolution during runtime

### 🎯 Intelligent Retrieval
- Context-aware graph traversal
- Similarity-based nearest neighbor search
- Activation-boosted relevance scoring
- Temporal decay for recency weighting

### 🔄 Memory Management
- Automatic pruning of inactive memories
- Capacity-constrained operation
- Memory consolidation and strengthening
- Type and temporal indexing

## Installation

```bash
# Clone the repository
git clone https://github.com/StuckInTheNet/Neural-Graph-Memory-NGM.git
cd Neural-Graph-Memory-NGM

# Install dependencies
pip install numpy

# For advanced features (optional)
pip install scipy networkx matplotlib
```

## Quick Start

```python
from neural_graph_memory import NeuralGraphMemory
import numpy as np

# Initialize NGM
ngm = NeuralGraphMemory(
    embedding_dim=512,
    temporal_threshold=60.0,      # seconds
    semantic_threshold=0.75,      # cosine similarity
    decay_rate=0.1,
    hebbian_alpha=0.3
)

# Add a memory with multimodal data
ngm.add_node(
    node_id="memory_001",
    modalities={
        'text': text_embedding,      # shape: (512,)
        'image': image_embedding,    # shape: (512,)
        'audio': audio_embedding,    # shape: (512,)
        'meta': metadata_vector      # shape: (512,)
    },
    node_type='event',
    metadata={'description': 'morning coffee', 'location': 'kitchen'}
)

# Retrieve similar memories
query_embedding = np.random.randn(512)
results = ngm.retrieve(query_embedding, k=5, use_traversal=True)

for node_id, score in results:
    node = ngm.nodes[node_id]
    print(f"{node_id}: {node.metadata} (score: {score:.3f})")
```

## Architecture

### Memory Node Structure

Each node contains:
- **Fused Embedding**: Multimodal representation vector
- **Modality Embeddings**: Individual embeddings per modality
- **Timestamp**: Creation time for temporal ordering
- **Node Type**: Entity, event, or concept
- **Metadata**: Arbitrary contextual information
- **Activation Count**: Access frequency tracking
- **Last Accessed**: Recency information

### Edge Types

1. **Temporal Edges**: Connect events close in time
2. **Semantic Edges**: Link conceptually similar memories
3. **Causal Edges**: Represent cause-effect relationships (extensible)

### Hebbian Update Rule

When a node is re-accessed:

```
h^(t+1) = α * h^(t) + (1 - α) * f_update(x)
```

Where:
- `h^(t)`: Current embedding
- `f_update(x)`: New incoming signal
- `α`: Memory retention coefficient (default: 0.3)

### Retrieval Algorithm

1. Compute similarity scores for all nodes
2. Apply temporal decay: `score * exp(-decay_rate * time_elapsed)`
3. Boost by activation: `score * (1 + 0.1 * log(1 + activation_count))`
4. Perform graph traversal from top candidates
5. Aggregate scores across traversal paths
6. Return top-k results

## API Reference

### `NeuralGraphMemory`

**Constructor Parameters:**
- `embedding_dim` (int): Dimensionality of embeddings (default: 512)
- `temporal_threshold` (float): Time window for temporal edges in seconds (default: 60.0)
- `semantic_threshold` (float): Cosine similarity threshold for semantic edges (default: 0.75)
- `decay_rate` (float): Temporal decay rate (default: 0.1)
- `hebbian_alpha` (float): Memory retention in Hebbian updates (default: 0.3)
- `max_nodes` (int): Maximum memory capacity (default: 10000)

**Methods:**

#### `add_node(node_id, modalities, node_type='event', metadata=None)`
Add or update a memory node.

**Parameters:**
- `node_id` (str): Unique identifier
- `modalities` (dict): Dictionary of modality embeddings
- `node_type` (str): 'event', 'entity', or 'concept'
- `metadata` (dict): Optional contextual information

**Returns:** `MemoryNode` object

#### `retrieve(query_embedding, k=10, use_traversal=True)`
Retrieve relevant memories.

**Parameters:**
- `query_embedding` (np.ndarray): Query vector
- `k` (int): Number of results
- `use_traversal` (bool): Use graph traversal or simple similarity

**Returns:** List of (node_id, score) tuples

#### `get_statistics()`
Get memory graph statistics.

**Returns:** Dictionary with node counts, edge counts, and graph metrics

#### `visualize_subgraph(center_node_id, depth=2)`
Extract subgraph around a node.

**Parameters:**
- `center_node_id` (str): Center node
- `depth` (int): Traversal depth

**Returns:** Dictionary with nodes and edges for visualization

## Use Cases

### 1. Conversational AI
Maintain context across long conversations with episodic memory of previous interactions.

```python
# Store conversation turn
ngm.add_node(
    node_id=f"turn_{turn_number}",
    modalities={'text': encode_text(user_message)},
    node_type='event',
    metadata={'speaker': 'user', 'turn': turn_number}
)

# Retrieve relevant context
context_nodes = ngm.retrieve(encode_text(current_query), k=3)
```

### 2. Embodied Agents
Track spatial and temporal experiences in navigation tasks.

```python
# Store observation
ngm.add_node(
    node_id=f"obs_{timestamp}",
    modalities={
        'image': vision_encoder(frame),
        'audio': audio_encoder(sounds),
        'meta': np.array([x, y, z, orientation])
    },
    node_type='event'
)
```

### 3. Video Understanding
Build episodic memory of video content with multimodal grounding.

```python
# Process video segment
ngm.add_node(
    node_id=f"segment_{i}",
    modalities={
        'image': clip_encode_frames(frames),
        'text': encode_caption(caption),
        'audio': encode_audio(audio_track)
    },
    node_type='event'
)
```

### 4. Personal Knowledge Management
Organize and retrieve personal information with contextual associations.

```python
# Store document
ngm.add_node(
    node_id=doc_id,
    modalities={'text': encode_document(content)},
    node_type='concept',
    metadata={'title': title, 'date': date, 'tags': tags}
)
```

## Performance Benchmarks

From the original paper experiments:

| Model | Recall@10 | MRR | Latency (ms) | Forgetting (%) |
|-------|-----------|-----|--------------|----------------|
| Memory Networks | 62.1 | 0.511 | 31.4 | 27.3 |
| GCN | 68.3 | 0.541 | 42.7 | 24.5 |
| DPR + GPT-3.5 | 72.4 | 0.590 | 63.9 | 22.0 |
| **NGM** | **79.5** | **0.662** | **29.8** | **15.7** |

NGM demonstrates:
- ✅ Superior retrieval accuracy
- ✅ Lower latency than dense retrievers
- ✅ Reduced forgetting over long episodes
- ✅ Better generalization to unseen content

## Advanced Usage

### Custom Fusion Functions

Override the fusion function for domain-specific needs:

```python
class CustomNGM(NeuralGraphMemory):
    def _fuse_modalities(self, modalities):
        # Implement custom cross-modal attention
        # or weighted fusion strategy
        pass
```

### Integration with Encoders

Use pre-trained encoders for real multimodal data:

```python
from transformers import CLIPProcessor, CLIPModel
import torch

# Initialize encoders
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def encode_image(image):
    inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        embedding = clip_model.get_image_features(**inputs)
    return embedding.numpy().flatten()

# Use in NGM
ngm.add_node(
    node_id="visual_memory",
    modalities={'image': encode_image(pil_image)},
    node_type='event'
)
```

### Memory Visualization

```python
import networkx as nx
import matplotlib.pyplot as plt

# Extract subgraph
subgraph = ngm.visualize_subgraph("memory_001", depth=2)

# Create NetworkX graph
G = nx.Graph()
for node in subgraph['nodes']:
    G.add_node(node['id'], **node)
for edge in subgraph['edges']:
    G.add_edge(edge['source'], edge['target'], weight=edge['weight'])

# Visualize
nx.draw(G, with_labels=True, node_color='lightblue', 
        node_size=500, font_size=8)
plt.show()
```

## Limitations

- **Manual Node Creation**: Current implementation requires explicit node definition. Future work will automate segmentation.
- **Scalability**: Very large graphs (>100k nodes) may require optimization with approximate nearest neighbor search.
- **Training Dynamics**: Graph updates are non-differentiable; end-to-end training requires additional mechanisms.

## Future Directions

- 🔄 Automated node creation via change-point detection
- 🎓 Reinforcement learning-based node creation policies
- 🔗 Integration with vector databases for hybrid indexing
- 🧮 Differentiable edge updates for end-to-end training
- 🌐 Multi-agent shared memory graphs
- 📊 Real-time visualization dashboard

## Citation

If you use this implementation in your research, please cite the original paper:

```bibtex
@article{fisher2025ngm,
  title={Neural Graph Memory: A Structured Approach to Long-Term Memory in Multimodal Agents},
  author={Fisher, Matthew},
  journal={arXiv preprint},
  year={2025}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. Areas of interest:
- Automated node segmentation algorithms
- Additional edge type implementations
- Performance optimizations
- Integration examples with popular frameworks
- Benchmark implementations

## License

MIT License - see LICENSE file for details

## Contact

- **Author**: Matthew Fisher
- **Email**: matthew_fisher@brown.edu
- **GitHub**: https://github.com/StuckInTheNet/Neural-Graph-Memory-NGM

## Acknowledgments

This work draws inspiration from cognitive neuroscience, particularly:
- Hippocampal episodic memory systems
- Hebbian learning and synaptic plasticity
- Graph neural networks and relational reasoning

Special thanks to the researchers whose work formed the foundation of this architecture.
