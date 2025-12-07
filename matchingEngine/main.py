"""
FastAPI endpoint for the Graph-Based Dating Matching System
"""
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
from models import Profile, Match, Gender, AgeGroup
from graph_matcher import GraphMatcher
from database import db
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Graph-Based Dating Matching API",
    description="Sophisticated graph-based matching system for dating applications",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the graph matcher (singleton instance)
matcher = GraphMatcher()

# Load profiles from database on startup
def load_profiles_from_db():
    """Load all profiles from Supabase into the graph matcher"""
    try:
        users = db.get_all_users()
        for user_data in users:
            profile = Profile(
                user_id=user_data['user_id'],
                name=user_data['name'],
                age=user_data['age'],
                gender=Gender(user_data['gender']),
                location=user_data['location'],
                interests=user_data['interests'],
                preferred_gender=[Gender(g) for g in user_data.get('preferred_gender', [])],
                preferred_age_group=[AgeGroup(a) for a in user_data.get('preferred_age_group', [])],
                bio=user_data.get('bio')
            )
            matcher.add_profile(profile)
        
        if len(users) > 0:
            matcher.train_embeddings()
            logger.info(f"Loaded {len(users)} profiles from database")
        else:
            logger.warning("No profiles found in database")
    except Exception as e:
        logger.error(f"Error loading profiles from database: {e}")

# Load profiles on startup
load_profiles_from_db()


# Request/Response Models
class ProfileRequest(BaseModel):
    """Request model for creating a profile"""
    user_id: str = Field(..., description="Unique user identifier")
    name: str = Field(..., description="User's name")
    age: int = Field(..., ge=18, le=100, description="User's age")
    gender: Gender = Field(..., description="User's gender")
    location: str = Field(..., description="User's location")
    interests: List[str] = Field(..., min_items=1, description="List of user interests")
    preferred_gender: List[Gender] = Field(default_factory=list, description="Preferred gender(s) for matches")
    preferred_age_group: List[AgeGroup] = Field(default_factory=list, description="Preferred age group(s)")
    bio: Optional[str] = Field(None, description="User bio/description")


class MatchRequest(BaseModel):
    """Request model for finding matches (simplified - only user_id required)"""
    user_id: str = Field(..., description="Unique user identifier to find matches for")


class UnmatchRequest(BaseModel):
    """Request model for unmatching users"""
    user_id: str = Field(..., description="ID of the user who is unmatching")
    unmatched_user_id: str = Field(..., description="ID of the user to unmatch with")


class UnmatchResponse(BaseModel):
    """Response model for unmatch operation"""
    message: str
    user_id: str
    unmatched_user_id: str


class MatchResponse(BaseModel):
    """Response model for a match"""
    user_id: str
    name: str
    age: int
    gender: Gender
    shared_interests: List[str]
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Similarity score between 0 and 1")
    bio: Optional[str] = None


class MatchesResponse(BaseModel):
    """Response model for matches endpoint"""
    user_id: str
    user_name: str
    total_matches: int
    matches: List[MatchResponse]


class ProfileResponse(BaseModel):
    """Response model for profile creation"""
    message: str
    user_id: str
    profile: ProfileRequest


class StatsResponse(BaseModel):
    """Response model for graph statistics"""
    total_nodes: int
    user_nodes: int
    interest_nodes: int
    total_edges: int
    average_degree: float
    clustering_coefficient: float
    is_connected: bool
    density: float


# API Endpoints

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "Graph-Based Dating Matching API",
        "version": "1.0.0",
        "endpoints": {
            "POST /api/profiles": "Create a new profile",
            "GET /api/profiles/{user_id}": "Get a specific profile",
            "GET /api/profiles": "Get all profiles",
            "POST /api/matches": "Find matches for a user (only user_id required, fetches from DB)",
            "GET /api/matches/{user_id}": "Get matches for an existing user (location-based)",
            "POST /api/unmatch": "Unmatch with a user",
            "GET /api/stats": "Get graph statistics"
        }
    }


@app.post("/api/profiles", response_model=ProfileResponse, status_code=status.HTTP_201_CREATED, tags=["Profiles"])
async def create_profile(profile_request: ProfileRequest):
    """
    Create a new user profile and add it to both the database and matching system
    
    - **user_id**: Unique identifier for the user
    - **name**: User's name
    - **age**: User's age (18-100)
    - **gender**: User's gender
    - **location**: User's location
    - **interests**: List of interests (minimum 1)
    - **preferred_gender**: List of preferred genders for matches
    - **preferred_age_group**: List of preferred age groups
    - **bio**: Optional bio/description
    """
    try:
        # Check if profile already exists in DB
        existing_user = db.get_user(profile_request.user_id)
        if existing_user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Profile with user_id '{profile_request.user_id}' already exists"
            )
        
        # Save to database
        user_data = {
            "user_id": profile_request.user_id,
            "name": profile_request.name,
            "age": profile_request.age,
            "gender": profile_request.gender.value,
            "location": profile_request.location,
            "interests": profile_request.interests,
            "preferred_gender": [g.value for g in profile_request.preferred_gender],
            "preferred_age_group": [a.value for a in profile_request.preferred_age_group],
            "bio": profile_request.bio
        }
        
        db_user = db.create_user(user_data)
        if not db_user:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to create profile in database"
            )
        
        # Create Profile object for graph matcher
        profile = Profile(
            user_id=profile_request.user_id,
            name=profile_request.name,
            age=profile_request.age,
            gender=profile_request.gender,
            location=profile_request.location,
            interests=profile_request.interests,
            preferred_gender=profile_request.preferred_gender,
            preferred_age_group=profile_request.preferred_age_group,
            bio=profile_request.bio
        )
        
        # Add to graph matcher
        matcher.add_profile(profile)
        matcher.train_embeddings()
        
        logger.info(f"Created profile for user: {profile_request.user_id}")
        
        return ProfileResponse(
            message="Profile created successfully",
            user_id=profile_request.user_id,
            profile=profile_request
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating profile: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating profile: {str(e)}"
        )


@app.get("/api/profiles/{user_id}", tags=["Profiles"])
async def get_profile(user_id: str):
    """Get a specific user profile"""
    if user_id not in matcher.profiles:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Profile with user_id '{user_id}' not found"
        )
    
    profile = matcher.profiles[user_id]
    return {
        "user_id": profile.user_id,
        "name": profile.name,
        "age": profile.age,
        "gender": profile.gender,
        "location": profile.location,
        "interests": profile.interests,
        "preferred_gender": [g.value for g in profile.preferred_gender],
        "preferred_age_group": [a.value for a in profile.preferred_age_group],
        "bio": profile.bio
    }


@app.get("/api/profiles", tags=["Profiles"])
async def get_all_profiles():
    """Get all user profiles"""
    profiles = []
    for user_id, profile in matcher.profiles.items():
        profiles.append({
            "user_id": profile.user_id,
            "name": profile.name,
            "age": profile.age,
            "gender": profile.gender.value,
            "location": profile.location,
            "interests": profile.interests,
            "preferred_gender": [g.value for g in profile.preferred_gender],
            "preferred_age_group": [a.value for a in profile.preferred_age_group],
            "bio": profile.bio
        })
    
    return {
        "total_profiles": len(profiles),
        "profiles": profiles
    }


@app.post("/api/matches", response_model=MatchesResponse, tags=["Matches"])
async def find_matches_for_profile(match_request: MatchRequest, top_k: int = 10):
    """
    Find matches for a user (location-based, excluding unmatched users)
    
    - **match_request**: Contains only user_id - profile data is fetched from database
    - **top_k**: Number of top matches to return (default: 10)
    
    Matches are filtered by:
    1. Same location as the user
    2. Excluding users who have been unmatched (bidirectional)
    3. Graph-based similarity scoring
    """
    try:
        user_id = match_request.user_id
        
        # Fetch user profile from database
        db_user = db.get_user(user_id)
        if not db_user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User '{user_id}' not found in database. Create profile first using POST /api/profiles"
            )
        
        # Check if profile exists in matcher, if not add it
        if user_id not in matcher.profiles:
            profile = Profile(
                user_id=db_user['user_id'],
                name=db_user['name'],
                age=db_user['age'],
                gender=Gender(db_user['gender']),
                location=db_user['location'],
                interests=db_user['interests'],
                preferred_gender=[Gender(g) for g in db_user.get('preferred_gender', [])],
                preferred_age_group=[AgeGroup(a) for a in db_user.get('preferred_age_group', [])],
                bio=db_user.get('bio')
            )
            
            # Add to graph
            matcher.add_profile(profile)
            matcher.train_embeddings()
            logger.info(f"Added profile to matcher: {user_id}")
        
        profile = matcher.profiles[user_id]
        
        # Get unmatched users (bidirectional)
        unmatched_users = db.get_mutual_unmatches(user_id)
        logger.info(f"User {user_id} has {len(unmatched_users)} unmatched users")
        
        # Find all matches
        all_matches = matcher.find_matches(user_id, top_k=top_k * 3)  # Get more initially
        
        # Filter matches by location and remove unmatched users
        filtered_matches = []
        for match in all_matches:
            # Skip if unmatched
            if match.user_id in unmatched_users:
                logger.debug(f"Skipping {match.user_id} - unmatched")
                continue
            
            # Check location
            match_profile = matcher.profiles.get(match.user_id)
            if match_profile:
                if match_profile.location == profile.location:
                    filtered_matches.append(match)
                else:
                    logger.debug(f"Skipping {match.user_id} - location mismatch: {match_profile.location} != {profile.location}")
            else:
                # Check database for location
                db_match_user = db.get_user(match.user_id)
                if db_match_user and db_match_user.get('location') == profile.location:
                    filtered_matches.append(match)
                else:
                    logger.debug(f"Skipping {match.user_id} - location mismatch in DB")
        
        # Limit to top_k
        filtered_matches = filtered_matches[:top_k]
        
        # Convert to response format
        match_responses = [
            MatchResponse(
                user_id=match.user_id,
                name=match.name,
                age=match.age,
                gender=match.gender,
                shared_interests=match.shared_interests,
                similarity_score=match.similarity_score,
                bio=match.bio
            )
            for match in filtered_matches
        ]
        
        logger.info(f"Found {len(match_responses)} location-filtered matches for {user_id}")
        
        return MatchesResponse(
            user_id=user_id,
            user_name=profile.name,
            total_matches=len(match_responses),
            matches=match_responses
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error finding matches: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error finding matches: {str(e)}"
        )


@app.get("/api/matches/{user_id}", response_model=MatchesResponse, tags=["Matches"])
async def get_matches(user_id: str, top_k: int = 10):
    """
    Get matches for an existing user profile (location-based, excluding unmatched users)
    
    - **user_id**: The user ID to find matches for
    - **top_k**: Number of top matches to return (default: 10)
    
    Matches are filtered by:
    1. Same location as the user
    2. Excluding users who have been unmatched (bidirectional)
    3. Graph-based similarity scoring
    """
    if user_id not in matcher.profiles:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Profile with user_id '{user_id}' not found. Create profile first using POST /api/profiles"
        )
    
    try:
        profile = matcher.profiles[user_id]
        
        # Get unmatched users (bidirectional)
        unmatched_users = db.get_mutual_unmatches(user_id)
        logger.info(f"User {user_id} has {len(unmatched_users)} unmatched users")
        
        # Find all matches
        all_matches = matcher.find_matches(user_id, top_k=top_k * 3)  # Get more initially
        
        # Filter matches by location and remove unmatched users
        filtered_matches = []
        for match in all_matches:
            # Skip if unmatched
            if match.user_id in unmatched_users:
                logger.debug(f"Skipping {match.user_id} - unmatched")
                continue
            
            # Check location
            match_profile = matcher.profiles.get(match.user_id)
            if match_profile:
                if match_profile.location == profile.location:
                    filtered_matches.append(match)
                else:
                    logger.debug(f"Skipping {match.user_id} - location mismatch: {match_profile.location} != {profile.location}")
            else:
                # Check database for location
                db_user = db.get_user(match.user_id)
                if db_user and db_user.get('location') == profile.location:
                    filtered_matches.append(match)
                else:
                    logger.debug(f"Skipping {match.user_id} - location mismatch in DB")
        
        # Limit to top_k
        filtered_matches = filtered_matches[:top_k]
        
        # Convert to response format
        match_responses = [
            MatchResponse(
                user_id=match.user_id,
                name=match.name,
                age=match.age,
                gender=match.gender,
                shared_interests=match.shared_interests,
                similarity_score=match.similarity_score,
                bio=match.bio
            )
            for match in filtered_matches
        ]
        
        logger.info(f"Found {len(match_responses)} location-filtered matches for {user_id}")
        
        return MatchesResponse(
            user_id=user_id,
            user_name=profile.name,
            total_matches=len(match_responses),
            matches=match_responses
        )
    
    except Exception as e:
        logger.error(f"Error finding matches: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error finding matches: {str(e)}"
        )




@app.post("/api/unmatch", response_model=UnmatchResponse, tags=["Unmatch"])
async def unmatch_users(unmatch_request: UnmatchRequest):
    """
    Unmatch a user with another user (stores in database)
    
    - **user_id**: ID of the user who is unmatching
    - **unmatched_user_id**: ID of the user to unmatch with
    
    This prevents these users from being matched with each other in the future.
    """
    try:
        # Validate both users exist
        user1 = db.get_user(unmatch_request.user_id)
        user2 = db.get_user(unmatch_request.unmatched_user_id)
        
        if not user1:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User '{unmatch_request.user_id}' not found"
            )
        
        if not user2:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User '{unmatch_request.unmatched_user_id}' not found"
            )
        
        # Check if they're the same user
        if unmatch_request.user_id == unmatch_request.unmatched_user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot unmatch with yourself"
            )
        
        # Add unmatch to database
        success = db.add_unmatch(unmatch_request.user_id, unmatch_request.unmatched_user_id)
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to record unmatch"
            )
        
        logger.info(f"User {unmatch_request.user_id} unmatched with {unmatch_request.unmatched_user_id}")
        
        return UnmatchResponse(
            message=f"Successfully unmatched {unmatch_request.user_id} with {unmatch_request.unmatched_user_id}",
            user_id=unmatch_request.user_id,
            unmatched_user_id=unmatch_request.unmatched_user_id
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error unmatching users: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error unmatching users: {str(e)}"
        )


@app.get("/api/stats", response_model=StatsResponse, tags=["Statistics"])
async def get_stats():
    """Get graph statistics"""
    try:
        stats = matcher.get_graph_stats()
        return StatsResponse(**stats)
    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting stats: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

