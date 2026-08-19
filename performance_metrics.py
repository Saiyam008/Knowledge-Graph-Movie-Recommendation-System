import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import logging
from collections import defaultdict

@dataclass
class QueryMetrics:
    query_time: float
    context_retrieval_time: float
    embedding_time: float
    response_generation_time: float
    similarity_scores: List[float]
    num_context_nodes: int
    response_length: int

@dataclass
class PerformanceMetrics:
    total_queries: int = 0
    successful_queries: int = 0
    failed_queries: int = 0
    total_response_time: float = 0.0
    avg_response_time: float = 0.0
    avg_context_retrieval_time: float = 0.0
    avg_embedding_time: float = 0.0
    avg_response_generation_time: float = 0.0
    avg_similarity_score: float = 0.0
    avg_context_nodes: float = 0.0
    avg_response_length: float = 0.0
    query_history: List[QueryMetrics] = field(default_factory=list)
    error_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def update(self, query_metrics: QueryMetrics, success: bool, error_type: Optional[str] = None):
        self.total_queries += 1
        
        if success:
            self.successful_queries += 1
            self.total_response_time += query_metrics.query_time
            self.avg_response_time = self.total_response_time / self.successful_queries
            
            # Update averages
            self.avg_context_retrieval_time = (
                (self.avg_context_retrieval_time * (self.successful_queries - 1) + 
                 query_metrics.context_retrieval_time) / self.successful_queries
            )
            
            self.avg_embedding_time = (
                (self.avg_embedding_time * (self.successful_queries - 1) + 
                 query_metrics.embedding_time) / self.successful_queries
            )
            
            self.avg_response_generation_time = (
                (self.avg_response_generation_time * (self.successful_queries - 1) + 
                 query_metrics.response_generation_time) / self.successful_queries
            )
            
            self.avg_similarity_score = (
                (self.avg_similarity_score * (self.successful_queries - 1) + 
                 np.mean(query_metrics.similarity_scores)) / self.successful_queries
            )
            
            self.avg_context_nodes = (
                (self.avg_context_nodes * (self.successful_queries - 1) + 
                 query_metrics.num_context_nodes) / self.successful_queries
            )
            
            self.avg_response_length = (
                (self.avg_response_length * (self.successful_queries - 1) + 
                 query_metrics.response_length) / self.successful_queries
            )
            
            self.query_history.append(query_metrics)
        else:
            self.failed_queries += 1
            if error_type:
                self.error_counts[error_type] += 1

    def get_success_rate(self) -> float:
        return (self.successful_queries / self.total_queries * 100) if self.total_queries > 0 else 0

    def get_error_distribution(self) -> Dict[str, float]:
        return {
            error_type: (count / self.failed_queries * 100) 
            for error_type, count in self.error_counts.items()
        } if self.failed_queries > 0 else {}

    def get_latency_percentiles(self) -> Dict[str, float]:
        if not self.query_history:
            return {}
            
        response_times = [m.query_time for m in self.query_history]
        return {
            "p50": np.percentile(response_times, 50),
            "p90": np.percentile(response_times, 90),
            "p95": np.percentile(response_times, 95),
            "p99": np.percentile(response_times, 99)
        }

    def get_performance_summary(self) -> Dict[str, float]:
        return {
            "total_queries": self.total_queries,
            "success_rate": self.get_success_rate(),
            "avg_response_time": self.avg_response_time,
            "avg_context_retrieval_time": self.avg_context_retrieval_time,
            "avg_embedding_time": self.avg_embedding_time,
            "avg_response_generation_time": self.avg_response_generation_time,
            "avg_similarity_score": self.avg_similarity_score,
            "avg_context_nodes": self.avg_context_nodes,
            "avg_response_length": self.avg_response_length,
            "error_distribution": self.get_error_distribution(),
            "latency_percentiles": self.get_latency_percentiles()
        }

class PerformanceMonitor:
    def __init__(self):
        self.metrics = PerformanceMetrics()
        self.logger = logging.getLogger(__name__)

    def start_operation(self) -> float:
        return time.time()

    def end_operation(self, start_time: float) -> float:
        return time.time() - start_time

    def log_query_metrics(self, query_metrics: QueryMetrics, success: bool, error_type: Optional[str] = None):
        self.metrics.update(query_metrics, success, error_type)
        
        # Log performance metrics periodically
        if self.metrics.total_queries % 100 == 0:
            summary = self.metrics.get_performance_summary()
            self.logger.info(f"Performance Summary: {summary}")

    def get_current_metrics(self) -> Dict:
        return self.metrics.get_performance_summary()