"""Canonical selected-type device adjacency construction; no promotion path."""


class DeviceAdjacency:
    def __new__(cls,search,query_count,pair_capacity,**options):
        from ._resident_search import PreparedSearch
        if not isinstance(search,PreparedSearch):raise ValueError('DeviceAdjacency requires a prepared typed device search')
        return search.workspace(query_count,pair_capacity,**options)
