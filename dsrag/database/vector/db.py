from abc import ABC, abstractmethod
from typing import Sequence
from dsrag.database.vector.types import ChunkMetadata, Vector, VectorSearchResult


from abc import ABC, abstractmethod
from typing import Sequence
from dsrag.database.vector.types import ChunkMetadata, Vector, VectorSearchResult


class VectorDB(ABC):
    subclasses = {}

    def __init_subclass__(cls, **kwargs):
        """This method is called when a class inherits from VectorDB."""
        super().__init_subclass__(**kwargs)
        # Register the subclass in the class-level dictionary for easy lookup.
        # This allows creating instances from a config dictionary using from_dict.
        cls.subclasses[cls.__name__] = cls

    def to_dict(self):
        """
        Serializes the vector database configuration into a dictionary.
        This base implementation gets the class name and calls a helper method
        that subclasses must implement to add their specific config.
        """
        config = self._config_to_dict()
        return {"_type": self.__class__.__name__, **config}

    @abstractmethod
    def _config_to_dict(self) -> dict:
        """
        Subclasses must implement this method to return a dictionary of their
        specific configuration parameters. This is used by `to_dict`.
        """
        pass

    @classmethod
    def from_dict(cls, config):
        """
        Creates a VectorDB instance from a configuration dictionary.
        """
        db_type = config.pop("_type")
        db_class = cls.subclasses.get(db_type)
        if db_class is None:
            raise ValueError(f"Unknown VectorDB type: {db_type}")
        # Subclasses must have a from_dict classmethod that can handle the
        # config dictionary.
        return db_class.from_dict(config)

    @abstractmethod
    def add_vectors(self, vectors: Sequence[Vector], metadata: Sequence[ChunkMetadata]) -> None:
        """
        Store a list of vectors with associated metadata.
        """
        """TODO: Implement this function"""
        pass

    @abstractmethod
    def remove_document(self, doc_id) -> None:
        """
        Remove all vectors and metadata associated with a given document ID.
        """
        """TODO: Implement this function"""
        pass

    @abstractmethod
    def search(self, query_vector, top_k=10) -> list[VectorSearchResult]:
        """
        Retrieve the top-k closest vectors to a given query vector.
        - needs to return results as list of dictionaries in this format:
        {
            'metadata':
                {
                    'doc_id': doc_id,
                    'chunk_index': chunk_index,
                    'chunk_header': chunk_header,
                    'chunk_text': chunk_text
                },
            'similarity': similarity,
        }
        """
        """TODO: Implement this function"""
        pass

    @abstractmethod
    def delete(self) -> None:
        """
        Delete the vector database.
        """
        """TODO: Implement this function"""
        pass
