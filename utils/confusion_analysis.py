"""
Confusion Analysis Tools
File: utils/confusion_analysis.py
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import json
import networkx as nx
from typing import Dict, List, Tuple
from tqdm import tqdm


def find_confusing_pairs(trainer, test_loader, threshold: float = 0.05) -> List[Dict]:
    """
    Tìm các cặp ký hiệu thường bị nhầm lẫn
    
    Args:
        trainer: VSLTrainer instance
        test_loader: Test DataLoader
        threshold: Confusion rate tối thiểu (0.05 = 5%)
    
    Returns:
        List of confusing pairs with metadata
    """
    trainer.model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for keypoints, labels, metadata in tqdm(test_loader, desc="Analyzing confusion"):
            keypoints = keypoints.to(trainer.device)
            labels = labels.to(trainer.device)
            masks = torch.stack([m['attention_mask'] for m in metadata]).to(trainer.device)
            
            outputs = trainer.model(keypoints, masks)
            preds = outputs['logits'].argmax(dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Normalize by row (true label)
    cm_normalized = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-8)
    
    # Find confusing pairs
    confusing_pairs = []
    
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j and cm_normalized[i, j] > threshold:
                word_true = trainer.idx_to_label.get(i, f"Class_{i}")
                word_pred = trainer.idx_to_label.get(j, f"Class_{j}")
                
                confusing_pairs.append({
                    'true_class': int(i),
                    'pred_class': int(j),
                    'true_word': word_true,
                    'pred_word': word_pred,
                    'confusion_rate': float(cm_normalized[i, j]),
                    'count': int(cm[i, j]),
                    'total': int(cm[i].sum())
                })
    
    # Sort by confusion rate
    confusing_pairs.sort(key=lambda x: x['confusion_rate'], reverse=True)
    
    # Print results
    print("=" * 100)
    print(f"FOUND {len(confusing_pairs)} CONFUSING PAIRS (threshold={threshold:.1%})")
    print("=" * 100)
    for idx, pair in enumerate(confusing_pairs[:20], 1):
        print(f"{idx:2d}. '{pair['true_word']:20s}' → '{pair['pred_word']:20s}' | "
              f"Rate: {pair['confusion_rate']:5.1%} ({pair['count']}/{pair['total']})")
    
    # Save to file
    with open('confusing_pairs.json', 'w', encoding='utf-8') as f:
        json.dump(confusing_pairs, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Saved to confusing_pairs.json")
    
    return confusing_pairs


def plot_confusion_graph(confusing_pairs: List[Dict], save_path: str = 'confusion_graph.png'):
    """Vẽ graph các ký hiệu bị nhầm"""
    G = nx.DiGraph()
    
    # Add edges (top 15 confusing pairs)
    for pair in confusing_pairs[:15]:
        G.add_edge(
            pair['true_word'],
            pair['pred_word'],
            weight=pair['confusion_rate']
        )
    
    # Plot
    plt.figure(figsize=(16, 12))
    pos = nx.spring_layout(G, k=2, iterations=50)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color='lightblue',
                          node_size=2000, alpha=0.9)
    
    # Draw edges
    edges = G.edges()
    weights = [G[u][v]['weight'] * 10 for u, v in edges]
    nx.draw_networkx_edges(G, pos, width=weights, alpha=0.6,
                          edge_color='red', arrows=True, arrowsize=20)
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
    
    plt.title('Confusion Graph - Top Confusing Sign Pairs', fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Confusion graph saved to {save_path}")


def analyze_per_class_accuracy(trainer, test_loader) -> Dict:
    """Phân tích accuracy cho từng class"""
    trainer.model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for keypoints, labels, metadata in test_loader:
            keypoints = keypoints.to(trainer.device)
            labels = labels.to(trainer.device)
            masks = torch.stack([m['attention_mask'] for m in metadata]).to(trainer.device)
            
            outputs = trainer.model(keypoints, masks)
            preds = outputs['logits'].argmax(dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Per-class accuracy
    class_accuracy = {}
    for i in range(len(cm)):
        if cm[i].sum() > 0:
            acc = cm[i, i] / cm[i].sum()
            class_accuracy[i] = {
                'word': trainer.idx_to_label.get(i, f"Class_{i}"),
                'accuracy': float(acc),
                'correct': int(cm[i, i]),
                'total': int(cm[i].sum())
            }
    
    # Sort by accuracy
    sorted_classes = sorted(class_accuracy.items(), key=lambda x: x[1]['accuracy'])
    
    print("\n" + "=" * 80)
    print("PER-CLASS ACCURACY ANALYSIS")
    print("=" * 80)
    print("\nWORST 10 CLASSES:")
    for idx, (class_id, info) in enumerate(sorted_classes[:10], 1):
        print(f"{idx:2d}. Class {class_id:2d} '{info['word']:20s}' | "
              f"Acc: {info['accuracy']:5.1%} ({info['correct']}/{info['total']})")
    
    print("\nBEST 10 CLASSES:")
    for idx, (class_id, info) in enumerate(sorted_classes[-10:], 1):
        print(f"{idx:2d}. Class {class_id:2d} '{info['word']:20s}' | "
              f"Acc: {info['accuracy']:5.1%} ({info['correct']}/{info['total']})")
    
    return class_accuracy


def visualize_feature_space(trainer, test_loader, method='tsne', save_path='feature_space.png'):
    """
    Visualize feature embeddings using t-SNE or UMAP
    
    Args:
        method: 'tsne' or 'umap'
    """
    from sklearn.manifold import TSNE
    
    trainer.model.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for keypoints, labels, metadata in tqdm(test_loader, desc="Extracting features"):
            keypoints = keypoints.to(trainer.device)
            labels = labels.to(trainer.device)
            masks = torch.stack([m['attention_mask'] for m in metadata]).to(trainer.device)
            
            outputs = trainer.model(keypoints, masks, return_features=True)
            features = outputs.get('features', outputs.get('raw_features'))
            
            if features is not None:
                all_features.append(features.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
    
    if not all_features:
        print("⚠️  Model doesn't return features. Skip visualization.")
        return
    
    # Concatenate
    features_array = np.concatenate(all_features, axis=0)
    labels_array = np.array(all_labels)
    
    # Reduce dimensions
    print(f"Running {method.upper()}...")
    if method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
    else:
        from umap import UMAP
        reducer = UMAP(n_components=2, random_state=42)
    
    embedded = reducer.fit_transform(features_array)
    
    # Plot
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(embedded[:, 0], embedded[:, 1],
                         c=labels_array, cmap='tab20',
                         alpha=0.6, s=20)
    plt.colorbar(scatter)
    plt.title(f'Feature Space Visualization ({method.upper()})', fontsize=16)
    plt.xlabel(f'{method.upper()}-1')
    plt.ylabel(f'{method.upper()}-2')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Feature space visualization saved to {save_path}")


def create_confusion_report(trainer, test_loader, output_dir: str = '.'):
    """
    Tạo báo cáo confusion hoàn chỉnh
    """
    from pathlib import Path
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("\n" + "=" * 80)
    print("GENERATING CONFUSION ANALYSIS REPORT")
    print("=" * 80)
    
    # 1. Find confusing pairs
    print("\n1. Finding confusing pairs...")
    confusing_pairs = find_confusing_pairs(trainer, test_loader, threshold=0.05)
    
    # 2. Plot confusion graph
    print("\n2. Creating confusion graph...")
    plot_confusion_graph(confusing_pairs, save_path=output_dir / 'confusion_graph.png')
    
    # 3. Per-class accuracy
    print("\n3. Analyzing per-class accuracy...")
    class_accuracy = analyze_per_class_accuracy(trainer, test_loader)
    
    # 4. Save analysis
    analysis = {
        'confusing_pairs': confusing_pairs,
        'per_class_accuracy': {
            k: v for k, v in class_accuracy.items()
        },
        'summary': {
            'total_confusing_pairs': len(confusing_pairs),
            'avg_confusion_rate': np.mean([p['confusion_rate'] for p in confusing_pairs]) if confusing_pairs else 0,
            'worst_class': min(class_accuracy.items(), key=lambda x: x[1]['accuracy'])[1]['word'],
            'best_class': max(class_accuracy.items(), key=lambda x: x[1]['accuracy'])[1]['word']
        }
    }
    
    with open(output_dir / 'confusion_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Complete analysis saved to {output_dir}")
    print("=" * 80)
    
    return confusing_pairs, class_accuracy
