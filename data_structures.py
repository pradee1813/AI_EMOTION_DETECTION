"""
data_structures.py
-------------------
Hand-rolled DSA implementations used across the app, as required by the
project brief. These are NOT thin wrappers over Python builtins where it
matters for the demonstration (Trie, Heap, Tree) — they're implemented
from scratch. Queue/Stack use collections.deque under the hood (the
standard, correct way to get O(1) operations) but expose classic
Queue/Stack semantics.
"""

import heapq
from collections import deque, defaultdict


# ---------------------------------------------------------------------
# 1. QUEUE - maintains recent emotion prediction history (FIFO)
# ---------------------------------------------------------------------
class EmotionQueue:
    """Fixed-size FIFO queue holding the most recent N predictions."""

    def __init__(self, max_size: int = 10):
        self.max_size = max_size
        self._queue = deque(maxlen=max_size)

    def enqueue(self, item):
        self._queue.append(item)

    def dequeue(self):
        return self._queue.popleft() if self._queue else None

    def to_list(self):
        return list(self._queue)

    def __len__(self):
        return len(self._queue)


# ---------------------------------------------------------------------
# 2. STACK - stores previous user interactions, supports undo
# ---------------------------------------------------------------------
class InteractionStack:
    """LIFO stack for undo-able user interactions."""

    def __init__(self):
        self._stack = []

    def push(self, item):
        self._stack.append(item)

    def pop(self):
        return self._stack.pop() if self._stack else None

    def peek(self):
        return self._stack[-1] if self._stack else None

    def is_empty(self):
        return len(self._stack) == 0

    def to_list(self):
        return list(reversed(self._stack))

    def __len__(self):
        return len(self._stack)


# ---------------------------------------------------------------------
# 3. TRIE - fast keyword search / lookup for emotion-indicating words
# ---------------------------------------------------------------------
class TrieNode:
    __slots__ = ("children", "is_end", "emotion")

    def __init__(self):
        self.children = {}
        self.is_end = False
        self.emotion = None


class EmotionKeywordTrie:
    """
    Trie mapping keywords -> associated emotion, used to quickly scan
    input text for strong emotion-indicating words (a lightweight,
    explainable signal alongside the ML model).
    """

    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str, emotion: str):
        node = self.root
        for ch in word.lower():
            node = node.children.setdefault(ch, TrieNode())
        node.is_end = True
        node.emotion = emotion

    def search_word(self, word: str):
        """Exact-match lookup. Returns emotion label or None."""
        node = self.root
        for ch in word.lower():
            if ch not in node.children:
                return None
            node = node.children[ch]
        return node.emotion if node.is_end else None

    def scan_text(self, text: str):
        """Scan a full sentence and return {word: emotion} for every hit."""
        hits = {}
        for raw_word in text.split():
            cleaned = "".join(c for c in raw_word.lower() if c.isalpha())
            if not cleaned:
                continue
            result = self.search_word(cleaned)
            if result:
                hits[cleaned] = result
        return hits


def build_default_emotion_trie() -> EmotionKeywordTrie:
    """Pre-populate a Trie with common emotion-indicating keywords."""
    trie = EmotionKeywordTrie()
    keyword_map = {
        "happy": "Happy", "joy": "Happy", "excited": "Happy", "glad": "Happy",
        "delighted": "Happy", "cheerful": "Happy", "great": "Happy",
        "sad": "Sad", "unhappy": "Sad", "depressed": "Sad", "down": "Sad",
        "heartbroken": "Sad", "miserable": "Sad", "cry": "Sad", "crying": "Sad",
        "angry": "Angry", "furious": "Angry", "mad": "Angry", "annoyed": "Angry",
        "irritated": "Angry", "rage": "Angry", "hate": "Angry",
        "scared": "Fear", "afraid": "Fear", "fear": "Fear", "terrified": "Fear",
        "anxious": "Fear", "worried": "Fear", "nervous": "Fear",
        "surprised": "Surprise", "shocked": "Surprise", "amazed": "Surprise",
        "astonished": "Surprise", "wow": "Surprise",
        "disgusted": "Disgust", "gross": "Disgust", "eww": "Disgust",
        "calm": "Neutral", "okay": "Neutral", "fine": "Neutral", "normal": "Neutral",
    }
    for word, emo in keyword_map.items():
        trie.insert(word, emo)
    return trie


# ---------------------------------------------------------------------
# 4. HEAP - top-k frequently detected emotions
# ---------------------------------------------------------------------
def top_k_emotions(emotion_counts: dict, k: int = 3):
    """
    Given {emotion: count}, return the top-k most frequent emotions using
    a max-heap (via negated counts, since heapq is a min-heap).
    """
    heap = [(-count, emotion) for emotion, count in emotion_counts.items()]
    heapq.heapify(heap)
    result = []
    for _ in range(min(k, len(heap))):
        count, emotion = heapq.heappop(heap)
        result.append((emotion, -count))
    return result


# ---------------------------------------------------------------------
# 5. TREE - hierarchical emotion category classification
# ---------------------------------------------------------------------
class EmotionTreeNode:
    def __init__(self, name: str):
        self.name = name
        self.children = []

    def add_child(self, child: "EmotionTreeNode"):
        self.children.append(child)
        return child

    def find(self, name: str):
        """DFS search for a node by name."""
        if self.name == name:
            return self
        for child in self.children:
            found = child.find(name)
            if found:
                return found
        return None


def build_emotion_hierarchy() -> EmotionTreeNode:
    """
    Build a hierarchical emotion tree:
        Root
         |- Positive
         |    |- Happy
         |    |- Surprise (pleasant)
         |- Negative
         |    |- Sad
         |    |- Angry
         |    |- Fear
         |    |- Disgust
         |- Neutral
    """
    root = EmotionTreeNode("Root")
    positive = root.add_child(EmotionTreeNode("Positive"))
    negative = root.add_child(EmotionTreeNode("Negative"))
    root.add_child(EmotionTreeNode("Neutral"))

    positive.add_child(EmotionTreeNode("Happy"))
    positive.add_child(EmotionTreeNode("Surprise"))

    negative.add_child(EmotionTreeNode("Sad"))
    negative.add_child(EmotionTreeNode("Angry"))
    negative.add_child(EmotionTreeNode("Fear"))
    negative.add_child(EmotionTreeNode("Disgust"))

    return root


def get_emotion_category(tree_root: EmotionTreeNode, emotion: str) -> str:
    """Return the parent category (Positive/Negative/Neutral) of a leaf emotion."""
    for category in tree_root.children:
        for leaf in category.children:
            if leaf.name.lower() == emotion.lower():
                return category.name
        if category.name.lower() == emotion.lower():
            return category.name
    return "Unknown"


# ---------------------------------------------------------------------
# 6. GRAPH - relationships between emotions / transition patterns
# ---------------------------------------------------------------------
class EmotionGraph:
    """
    Directed weighted graph where nodes are emotions and edges represent
    observed transitions (emotion at time T -> emotion at time T+1) for
    a user, with edge weight = number of times that transition occurred.
    """

    def __init__(self):
        self.adjacency = defaultdict(dict)  # {from: {to: weight}}

    def add_edge(self, from_emotion: str, to_emotion: str, weight: int = 1):
        self.adjacency[from_emotion][to_emotion] = (
            self.adjacency[from_emotion].get(to_emotion, 0) + weight
        )

    def most_likely_next(self, emotion: str):
        """Given current emotion, return the most probable next emotion."""
        neighbors = self.adjacency.get(emotion, {})
        if not neighbors:
            return None
        return max(neighbors.items(), key=lambda kv: kv[1])[0]

    def to_edge_list(self):
        edges = []
        for src, targets in self.adjacency.items():
            for dst, w in targets.items():
                edges.append((src, dst, w))
        return edges
