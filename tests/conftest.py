import pytest
import os
import sys

# Add vmem to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '.claude', 'mcp-servers'))

@pytest.fixture
def tmp_vmem_db(tmp_path):
    """Path to a fresh synthetic vmem.db in a temp directory.

    The store creates the schema (via migrations) on init, so tests do
    not depend on any real/local database file.
    """
    return str(tmp_path / "vmem.db")

@pytest.fixture
def migrated_store(tmp_vmem_db):
    """MemoryVectorStore pointing at temp DB (migrations run on init)."""
    from vmem.store import MemoryVectorStore
    store = MemoryVectorStore(db_path=tmp_vmem_db)
    yield store
    store.close()
