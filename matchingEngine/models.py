from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class Gender(str, Enum):
    MALE = "male"
    FEMALE = "female"
    NON_BINARY = "non_binary"
    OTHER = "other"

class AgeGroup(str, Enum):
    YOUNG = "18-25"
    ADULT = "26-35"
    MATURE = "36-45"
    SENIOR = "46+"

class Profile(BaseModel):
    user_id: str
    name: str
    age: int
    gender: Gender
    location: str
    interests: List[str] = Field(default_factory=list)
    preferred_gender: List[Gender] = Field(default_factory=list)
    preferred_age_group: List[AgeGroup] = Field(default_factory=list)
    bio: Optional[str] = None

class Match(BaseModel):
    user_id: str
    name: str
    age: int
    gender: Gender
    shared_interests: List[str]
    similarity_score: float
    bio: Optional[str] = None

