"""
Sophisticated Graph-Based Matching Engine
Uses bipartite graphs, Node2Vec embeddings, and similarity metrics for matching
"""
import networkx as nx
import numpy as np
from typing import List, Dict, Tuple, Set
from node2vec import Node2Vec
from sklearn.metrics.pairwise import cosine_similarity
from models import Profile, Match, Gender, AgeGroup
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GraphMatcher:
    """
    Advanced graph-based matching system that:
    1. Constructs a bipartite graph of users and interests
    2. Generates graph embeddings using Node2Vec
    3. Computes similarity between user embeddings
    4. Applies preference filters
    """
    
    def __init__(self, dimensions: int = 128, walk_length: int = 30, num_walks: int = 200):
        """
        Initialize the graph matcher with embedding parameters
        
        Args:
            dimensions: Embedding vector dimensions
            walk_length: Length of random walks for Node2Vec
            num_walks: Number of walks per node
        """
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.graph = nx.Graph()
        self.profiles: Dict[str, Profile] = {}
        self.user_embeddings: Dict[str, np.ndarray] = {}
        self.interest_nodes: Set[str] = set()
        self.is_trained = False
        
        # Interest normalization mapping (handles semantic similarity)
        self.interest_normalization = {
            'gaming': ['gaming', 'video games', 'game'],
            'photography': ['photography', 'photo'],
            'programming': ['programming', 'web development', 'mobile apps'],
            'travel': ['travel', 'backpacking', 'city exploration'],
            'outdoor': ['hiking', 'camping', 'rock climbing', 'backpacking'],
            'fitness': ['gym', 'fitness', 'running', 'cycling'],
            'music': ['music', 'concerts', 'guitar'],
            'reading': ['reading', 'book clubs', 'literature'],
            'writing': ['writing', 'poetry'],
        }
        
        # Interest category mapping (for category-level matching)
        self.interest_categories = {
            'sports': ['basketball', 'soccer', 'tennis', 'swimming', 'running', 'cycling', 'yoga', 'gym', 'fitness'],
            'arts': ['painting', 'photography', 'music', 'dancing', 'theater', 'writing', 'poetry', 'sculpture', 'art', 'design', 'fashion'],
            'tech': ['programming', 'gaming', 'ai/ml', 'robotics', 'cryptocurrency', 'web development', 'mobile apps', 'video games'],
            'outdoor': ['hiking', 'camping', 'rock climbing', 'surfing', 'skiing', 'fishing', 'gardening', 'backpacking', 'mountain biking', 'adventure sports'],
            'food': ['cooking', 'baking', 'wine tasting', 'food blogging', 'restaurant hopping', 'bbq'],
            'travel': ['backpacking', 'city exploration', 'beach holidays', 'mountain trips', 'cultural tours', 'travel'],
            'entertainment': ['movies', 'tv shows', 'anime', 'comics', 'board games', 'video games', 'concerts', 'dancing', 'nightlife', 'music festivals', 'social events'],
            'lifestyle': ['meditation', 'reading', 'fashion', 'fitness', 'wellness', 'minimalism', 'sustainability', 'book clubs', 'literature'],
            'social': ['volunteering', 'networking', 'social causes', 'community events', 'meetups'],
            'academic': ['science', 'history', 'philosophy', 'languages', 'research', 'education']
        }
        
        # Optimized similarity weights (tuned for better accuracy)
        # 45% embedding (structural), 35% interest overlap (direct), 20% category match (semantic)
        self.embedding_weight = 0.45
        self.interest_weight = 0.35
        self.category_weight = 0.20
    
    def _normalize_interest(self, interest: str) -> str:
        """Normalize interest names to handle variations"""
        interest_lower = interest.lower().strip()
        
        # Check if this interest matches any normalization group
        for normalized, variants in self.interest_normalization.items():
            if any(variant in interest_lower or interest_lower in variant for variant in variants):
                return normalized
        
        # Return normalized version (lowercase, underscores)
        return re.sub(r'[^a-z0-9]', '_', interest_lower)
    
    def _are_interests_similar(self, interest1: str, interest2: str) -> bool:
        """Check if two interests are semantically similar"""
        norm1 = self._normalize_interest(interest1)
        norm2 = self._normalize_interest(interest2)
        
        # Exact match after normalization
        if norm1 == norm2:
            return True
        
        # Check if they're in the same normalization group
        for normalized, variants in self.interest_normalization.items():
            if norm1 in variants and norm2 in variants:
                return True
            if norm1 == normalized and norm2 in variants:
                return True
            if norm2 == normalized and norm1 in variants:
                return True
        
        return False
    
    def _get_interest_category(self, interest: str) -> str:
        """Get the category for an interest"""
        interest_lower = self._normalize_interest(interest)
        
        for category, interests in self.interest_categories.items():
            if interest_lower in interests:
                return category
        
        return 'other'
    
    def _get_category_overlap(self, interests1: set, interests2: set) -> float:
        """Calculate category-level overlap between two interest sets"""
        categories1 = set(self._get_interest_category(int) for int in interests1)
        categories2 = set(self._get_interest_category(int) for int in interests2)
        
        if not categories1 or not categories2:
            return 0.0
        
        intersection = len(categories1 & categories2)
        union = len(categories1 | categories2)
        
        return intersection / union if union > 0 else 0.0
        
    def add_profile(self, profile: Profile) -> None:
        """Add a user profile to the graph (pure bipartite structure)"""
        self.profiles[profile.user_id] = profile
        
        # Add user node with bipartite attribute
        self.graph.add_node(profile.user_id, node_type='user', bipartite=0,
                          gender=profile.gender.value, age=profile.age)
        
        # Add interest nodes and edges (pure bipartite: users only connect to interests)
        for interest in profile.interests:
            normalized = self._normalize_interest(interest)
            interest_node = f"interest_{normalized}"
            self.interest_nodes.add(interest_node)
            # Interest nodes are bipartite set 1
            self.graph.add_node(interest_node, node_type='interest', bipartite=1)
            # Weight edges by interest importance (could be enhanced later)
            self.graph.add_edge(profile.user_id, interest_node, weight=1.0)
        
        self.is_trained = False  # Need to retrain after adding profile
    
    def train_embeddings(self) -> None:
        """
        Train Node2Vec embeddings using proper bipartite graph approach.
        Creates a user-to-user projection for better embeddings.
        """
        if len(self.profiles) < 2:
            logger.warning("Not enough profiles to train embeddings")
            return
        
        logger.info(f"Training embeddings on bipartite graph with {self.graph.number_of_nodes()} nodes "
                   f"and {self.graph.number_of_edges()} edges")
        
        # Create user-to-user projection graph (users connected by shared interests)
        # This is the proper way to use Node2Vec for bipartite matching
        user_projection = nx.Graph()
        user_nodes = list(self.profiles.keys())
        
        # Add all user nodes
        for user_id in user_nodes:
            user_projection.add_node(user_id)
        
        # Create edges between users based on shared interests (weighted)
        for i, user_id1 in enumerate(user_nodes):
            profile1 = self.profiles[user_id1]
            for user_id2 in user_nodes[i+1:]:
                profile2 = self.profiles[user_id2]
                
                # Find exact matches
                exact_shared = set(profile1.interests) & set(profile2.interests)
                
                # Find semantically similar interests
                similar_count = 0
                matched_int2 = set()
                for int1 in profile1.interests:
                    if int1 in exact_shared:
                        continue
                    for int2 in profile2.interests:
                        if int2 not in matched_int2 and self._are_interests_similar(int1, int2):
                            similar_count += 1
                            matched_int2.add(int2)
                            break
                
                # Calculate weight based on shared interests
                total_shared = len(exact_shared) + (similar_count * 0.7)
                if total_shared > 0:
                    # Weight: normalized by max interests count
                    weight = total_shared / max(len(profile1.interests), len(profile2.interests))
                    user_projection.add_edge(user_id1, user_id2, 
                                           weight=weight, 
                                           shared_count=len(exact_shared),
                                           similar_count=similar_count)
        
        logger.info(f"Created user projection with {user_projection.number_of_nodes()} nodes "
                   f"and {user_projection.number_of_edges()} edges")
        
        # Now use Node2Vec on the user-to-user projection (proper homogeneous graph)
        node2vec = Node2Vec(
            user_projection,
            dimensions=self.dimensions,
            walk_length=self.walk_length,
            num_walks=self.num_walks,
            workers=1,
            p=1,  # Return parameter
            q=1   # In-out parameter
        )
        
        # Train the model
        model = node2vec.fit(window=10, min_count=1, batch_words=4)
        
        # Extract embeddings for user nodes
        self.user_embeddings = {
            user_id: model.wv[user_id] for user_id in user_nodes
        }
        
        self.is_trained = True
        logger.info(f"Generated embeddings for {len(self.user_embeddings)} users")
    
    def _get_age_group(self, age: int) -> AgeGroup:
        """Determine age group from age"""
        if age <= 25:
            return AgeGroup.YOUNG
        elif age <= 35:
            return AgeGroup.ADULT
        elif age <= 45:
            return AgeGroup.MATURE
        else:
            return AgeGroup.SENIOR
    
    def _check_preferences(self, user_profile: Profile, candidate_profile: Profile) -> bool:
        """Check if candidate matches user's preferences"""
        # Check gender preference
        if user_profile.preferred_gender:
            if candidate_profile.gender not in user_profile.preferred_gender:
                return False
        
        # Check age group preference
        if user_profile.preferred_age_group:
            candidate_age_group = self._get_age_group(candidate_profile.age)
            if candidate_age_group not in user_profile.preferred_age_group:
                return False
        
        # Check reverse preferences (candidate should also be interested)
        if candidate_profile.preferred_gender:
            if user_profile.gender not in candidate_profile.preferred_gender:
                return False
        
        if candidate_profile.preferred_age_group:
            user_age_group = self._get_age_group(user_profile.age)
            if user_age_group not in candidate_profile.preferred_age_group:
                return False
        
        return True
    
    def compute_similarity(self, user_id1: str, user_id2: str) -> float:
        """
        Compute similarity between two users using multiple metrics:
        1. Graph embedding cosine similarity
        2. Interest overlap (Jaccard similarity)
        3. Combined weighted score
        """
        if not self.is_trained:
            self.train_embeddings()
        
        if user_id1 not in self.user_embeddings or user_id2 not in self.user_embeddings:
            return 0.0
        
        # Graph embedding similarity
        embedding_sim = cosine_similarity(
            [self.user_embeddings[user_id1]],
            [self.user_embeddings[user_id2]]
        )[0][0]
        
        # Interest overlap (Jaccard similarity with semantic awareness)
        profile1 = self.profiles[user_id1]
        profile2 = self.profiles[user_id2]
        interests1 = set(profile1.interests)
        interests2 = set(profile2.interests)
        
        if not interests1 or not interests2:
            jaccard_sim = 0.0
        else:
            # Count exact matches
            exact_intersection = len(interests1 & interests2)
            
            # Count semantically similar interests
            similar_count = 0
            matched_int2 = set()
            for int1 in interests1:
                if int1 in interests2:
                    continue
                for int2 in interests2:
                    if int2 not in matched_int2 and self._are_interests_similar(int1, int2):
                        similar_count += 1
                        matched_int2.add(int2)
                        break
            
            # Weight similar interests at 70% for Jaccard calculation
            effective_intersection = exact_intersection + (similar_count * 0.7)
            union = len(interests1 | interests2)
            jaccard_sim = effective_intersection / union if union > 0 else 0.0
        
        # Graph structure similarity (using edge weights from user projection)
        # We need to check if users share interests (through bipartite graph)
        profile1 = self.profiles[user_id1]
        profile2 = self.profiles[user_id2]
        
        # Calculate connection strength through shared interests
        exact_shared = set(profile1.interests) & set(profile2.interests)
        similar_count = 0
        for int1 in profile1.interests:
            if int1 in exact_shared:
                continue
            for int2 in profile2.interests:
                if self._are_interests_similar(int1, int2):
                    similar_count += 1
                    break
        
        total_shared = len(exact_shared) + (similar_count * 0.7)
        if total_shared > 0:
            edge_weight = total_shared / max(len(profile1.interests), len(profile2.interests))
        else:
            edge_weight = 0.0
        
        # Category-level overlap (semantic similarity)
        category_overlap = self._get_category_overlap(interests1, interests2)
        
        # Negative sampling: penalize very dissimilar profiles
        # If both embedding and interest similarity are very low, apply penalty
        if embedding_sim < 0.1 and jaccard_sim < 0.1:
            penalty = 0.15  # Reduce score by 15% for very dissimilar pairs
        else:
            penalty = 0.0
        
        # Combined similarity score (optimized weighted combination)
        # 45% embedding (structural), 35% interest overlap (direct), 20% category match (semantic)
        combined_score = (
            self.embedding_weight * embedding_sim +
            self.interest_weight * jaccard_sim +
            self.category_weight * category_overlap +
            (0.1 * edge_weight)  # Small boost for direct connections
        )
        
        # Apply negative sampling penalty
        combined_score = max(0.0, combined_score - penalty)
        
        # Cap similarity at 1.0 (100%) to prevent over-scoring
        combined_score = min(1.0, combined_score)
        
        return float(combined_score)
    
    def find_matches(self, user_id: str, top_k: int = 10) -> List[Match]:
        """
        Find top matches for a user using sophisticated graph-based matching
        
        Args:
            user_id: ID of the user to find matches for
            top_k: Number of top matches to return
            
        Returns:
            List of Match objects sorted by similarity score
        """
        if user_id not in self.profiles:
            return []
        
        if not self.is_trained:
            self.train_embeddings()
        
        user_profile = self.profiles[user_id]
        matches = []
        
        for candidate_id, candidate_profile in self.profiles.items():
            if candidate_id == user_id:
                continue
            
            # Check preferences
            if not self._check_preferences(user_profile, candidate_profile):
                continue
            
            # Compute similarity
            similarity = self.compute_similarity(user_id, candidate_id)
            
            # Find shared interests (exact matches and semantically similar)
            exact_shared = list(
                set(user_profile.interests) & set(candidate_profile.interests)
            )
            
            # Find semantically similar interests
            similar_interests = []
            for int1 in user_profile.interests:
                if int1 in exact_shared:
                    continue
                for int2 in candidate_profile.interests:
                    if int2 not in exact_shared and self._are_interests_similar(int1, int2):
                        similar_interests.append(f"{int1}/{int2}")
                        break
            
            shared_interests = exact_shared + similar_interests
            
            matches.append(Match(
                user_id=candidate_id,
                name=candidate_profile.name,
                age=candidate_profile.age,
                gender=candidate_profile.gender,
                shared_interests=shared_interests,
                similarity_score=similarity,
                bio=candidate_profile.bio
            ))
        
        # Sort by similarity score (descending)
        matches.sort(key=lambda x: x.similarity_score, reverse=True)
        
        return matches[:top_k]
    
    def get_graph_stats(self) -> Dict:
        """Get statistics about the graph structure"""
        if not self.graph.nodes():
            return {"nodes": 0, "edges": 0, "users": 0, "interests": 0}
        
        user_nodes = [n for n in self.graph.nodes() if n in self.profiles]
        interest_nodes = [n for n in self.graph.nodes() if n not in self.profiles]
        
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "user_nodes": len(user_nodes),
            "interest_nodes": len(interest_nodes),
            "average_degree": sum(dict(self.graph.degree()).values()) / self.graph.number_of_nodes() if self.graph.number_of_nodes() > 0 else 0,
            "is_connected": nx.is_connected(self.graph) if self.graph.number_of_nodes() > 0 else False,
            "density": nx.density(self.graph),
            "clustering_coefficient": nx.average_clustering(self.graph) if self.graph.number_of_nodes() > 0 else 0
        }

