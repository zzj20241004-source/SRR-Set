"""SRR-Set for high-order complementary API recommendation."""
def __getattr__(name):
    if name == 'SRRSet':
        from .model import SRRSet
        return SRRSet
    raise AttributeError(name)
