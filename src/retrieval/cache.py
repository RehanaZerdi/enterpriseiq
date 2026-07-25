"""
Query Cache module for EnterpriseIQ.

Provides an in-memory TTL-based cache for storing and reusing frequent hybrid search results,
enforcing tenant isolation via compound lookup keys.
"""

import time
from typing import Any, Dict, List, Optional


class QueryCache:
    """
    In-memory cache for storing query results with Time-To-Live (TTL) expiration.
    
    Includes hit/miss tracking and manual/lazy cleanup mechanisms.
    """

    def __init__(self, ttl_seconds: int = 3600) -> None:
        """
        Initializes the query cache.
        
        Args:
            ttl_seconds: Lifespan of each cached entry in seconds. Defaults to 3600 (1 hour).
        """
        # Internal cache map: key -> {"result": Any, "timestamp": float}
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.ttl: int = ttl_seconds
        
        # Statistics trackers
        self._hits: int = 0
        self._misses: int = 0

    def _make_key(self, query: str, tenant_id: str) -> str:
        """
        Generates a tenant-scoped cache key based on query content.
        
        Args:
            query: The user search query string.
            tenant_id: The tenant identifier.
            
        Returns:
            A string key in the format: tenant_id:query_hash
        """
        cleaned_query = query.lower().strip()
        # Using Python's built-in hash which is process-stable for in-memory lifetime.
        query_hash = hash(cleaned_query)
        return f"{tenant_id}:{query_hash}"

    def get(self, query: str, tenant_id: str) -> Optional[List[Dict[str, Any]]]:
        """
        Retrieves a cached search result if it exists and has not expired.
        
        Args:
            query: The search query string.
            tenant_id: The tenant identifier.
            
        Returns:
            The list of result dictionaries if hit, else None.
        """
        key = self._make_key(query, tenant_id)
        current_time = time.time()
        
        if key in self._cache:
            entry = self._cache[key]
            # Check if entry is still within its TTL window
            if current_time - entry["timestamp"] <= self.ttl:
                self._hits += 1
                return entry["result"]
            else:
                # Lazy removal of expired entry on access
                del self._cache[key]
                
        self._misses += 1
        return None

    def set(self, query: str, tenant_id: str, result: List[Dict[str, Any]]) -> None:
        """
        Caches a query result with the current timestamp.
        
        Args:
            query: The search query string.
            tenant_id: The tenant identifier.
            result: The list of search results to cache.
        """
        key = self._make_key(query, tenant_id)
        self._cache[key] = {
            "result": result,
            "timestamp": time.time()
        }

    def clear_expired(self) -> int:
        """
        Scans and removes all expired entries from the cache.
        
        Returns:
            The number of expired entries removed.
        """
        current_time = time.time()
        expired_keys = [
            key for key, entry in self._cache.items()
            if current_time - entry["timestamp"] > self.ttl
        ]
        
        for key in expired_keys:
            del self._cache[key]
            
        return len(expired_keys)

    def stats(self) -> Dict[str, Any]:
        """
        Computes and returns cache performance statistics.
        
        Returns:
            A dictionary containing:
            {
                "total_entries": int,
                "expired_entries": int,
                "hit_rate": float
            }
        """
        current_time = time.time()
        total_entries = len(self._cache)
        
        expired_entries = sum(
            1 for entry in self._cache.values()
            if current_time - entry["timestamp"] > self.ttl
        )
        
        total_requests = self._hits + self._misses
        hit_rate = float(self._hits) / total_requests if total_requests > 0 else 0.0
        
        return {
            "total_entries": total_entries,
            "expired_entries": expired_entries,
            "hit_rate": round(hit_rate, 4)
        }


# Expose a global query cache singleton
query_cache = QueryCache()
