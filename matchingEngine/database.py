"""
Database connection and operations using Supabase
"""
from supabase import create_client, Client
from typing import List, Optional, Dict, Any
import os
from dotenv import load_dotenv
import logging

load_dotenv()

logger = logging.getLogger(__name__)

# Supabase configuration
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")

if not SUPABASE_URL or not SUPABASE_ANON_KEY:
    raise ValueError("SUPABASE_URL and SUPABASE_ANON_KEY must be set in .env file")

# Create Supabase client
supabase: Client = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)


class DatabaseManager:
    """Manage database operations for the dating app"""
    
    @staticmethod
    def get_user(user_id: str) -> Optional[Dict[Any, Any]]:
        """Get a user from the database"""
        try:
            response = supabase.table("users").select("*").eq("user_id", user_id).execute()
            return response.data[0] if response.data else None
        except Exception as e:
            logger.error(f"Error getting user {user_id}: {e}")
            return None
    
    @staticmethod
    def get_all_users() -> List[Dict[Any, Any]]:
        """Get all active users from the database"""
        try:
            response = supabase.table("users").select("*").eq("is_active", True).execute()
            return response.data if response.data else []
        except Exception as e:
            logger.error(f"Error getting all users: {e}")
            return []
    
    @staticmethod
    def get_users_by_location(location: str) -> List[Dict[Any, Any]]:
        """Get all active users in a specific location"""
        try:
            response = supabase.table("users").select("*").eq("location", location).eq("is_active", True).execute()
            return response.data if response.data else []
        except Exception as e:
            logger.error(f"Error getting users by location {location}: {e}")
            return []
    
    @staticmethod
    def create_user(user_data: Dict[Any, Any]) -> Optional[Dict[Any, Any]]:
        """Create a new user in the database"""
        try:
            response = supabase.table("users").insert(user_data).execute()
            return response.data[0] if response.data else None
        except Exception as e:
            logger.error(f"Error creating user: {e}")
            return None
    
    @staticmethod
    def update_user(user_id: str, user_data: Dict[Any, Any]) -> Optional[Dict[Any, Any]]:
        """Update a user in the database"""
        try:
            response = supabase.table("users").update(user_data).eq("user_id", user_id).execute()
            return response.data[0] if response.data else None
        except Exception as e:
            logger.error(f"Error updating user {user_id}: {e}")
            return None
    
    @staticmethod
    def get_unmatched_users(user_id: str) -> List[str]:
        """Get list of user IDs that the given user has unmatched with"""
        try:
            response = supabase.table("unmatches").select("unmatched_user_id").eq("user_id", user_id).execute()
            if response.data:
                return [item["unmatched_user_id"] for item in response.data]
            return []
        except Exception as e:
            logger.error(f"Error getting unmatched users for {user_id}: {e}")
            return []
    
    @staticmethod
    def get_mutual_unmatches(user_id: str) -> List[str]:
        """Get list of user IDs that have unmatched with the given user (bidirectional)"""
        try:
            # Users that current user unmatched
            response1 = supabase.table("unmatches").select("unmatched_user_id").eq("user_id", user_id).execute()
            unmatched_by_user = [item["unmatched_user_id"] for item in response1.data] if response1.data else []
            
            # Users that unmatched current user
            response2 = supabase.table("unmatches").select("user_id").eq("unmatched_user_id", user_id).execute()
            unmatched_with_user = [item["user_id"] for item in response2.data] if response2.data else []
            
            # Combine both lists (bidirectional)
            all_unmatched = list(set(unmatched_by_user + unmatched_with_user))
            return all_unmatched
        except Exception as e:
            logger.error(f"Error getting mutual unmatches for {user_id}: {e}")
            return []
    
    @staticmethod
    def add_unmatch(user_id: str, unmatched_user_id: str) -> bool:
        """Add an unmatch record (user_id unmatches unmatched_user_id)"""
        try:
            supabase.table("unmatches").insert({
                "user_id": user_id,
                "unmatched_user_id": unmatched_user_id
            }).execute()
            logger.info(f"User {user_id} unmatched with {unmatched_user_id}")
            return True
        except Exception as e:
            logger.error(f"Error adding unmatch: {e}")
            return False
    
    @staticmethod
    def are_users_unmatched(user_id1: str, user_id2: str) -> bool:
        """Check if two users have unmatched with each other (bidirectional)"""
        try:
            # Check both directions
            response = supabase.rpc("are_users_unmatched", {
                "p_user_id": user_id1,
                "p_other_user_id": user_id2
            }).execute()
            return response.data if response.data is not None else False
        except Exception as e:
            logger.error(f"Error checking if users are unmatched: {e}")
            # Fallback: check manually
            try:
                response1 = supabase.table("unmatches").select("id").eq("user_id", user_id1).eq("unmatched_user_id", user_id2).execute()
                response2 = supabase.table("unmatches").select("id").eq("user_id", user_id2).eq("unmatched_user_id", user_id1).execute()
                return bool(response1.data or response2.data)
            except:
                return False


# Convenience instance
db = DatabaseManager()

