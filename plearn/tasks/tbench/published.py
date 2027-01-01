"""SHA-256 of the 15 published compressed grade files, indexed by method and seed.

The integer after each digest is the number of rows without verifier_status.
Only byte-identical historical files can use this exception.
"""

PUBLISHED = {
    "base": (
        ("ea58eb140931335f9e49df0794c8db7954eb399cda12a534b1fdb92ebe8b3272", 0),
        ("b5d3c6331d8faec6ce695b8893891a4afb529f83d2b7a97ebd81353263e6b4c4", 0),
        ("8e2579f4531c633651267d6a1e70152f0fe52afb02c54216d2063a402f3814e0", 0),
        ("f2f75d432f211851688cd21b5bbd1ded3e0011ab22e3b38e3e3dff567d3ba8e4", 0),
        ("4675f4f8065b8aef6bae2ce25539ab4c5d73cde0dd58bf4f44e6d0fd603c1c28", 0),
    ),
    "belief": (
        ("e6c8c7ffe9bad5b17f17ca4e985de05f51235120c733a0d2cabbd9c5d9a39e83", 85),
        ("fdaf0dfb22257d5a48120eead6aeb33f1b13901505119bfe2d7678c3211b0ae5", 86),
        ("436fe813171b5267733e70e326d9c990cd1f45ee0d4a598dcc489b4e6e86b8a1", 86),
        ("df91ed76e66cd253048279c0a1efe5e3bbf62a838555c2dd8390b06e64729037", 0),
        ("6e086a1e9e73f064d9c7710ecc0381a6dbe3f816d097d56f93967bb8e6908ccc", 0),
    ),
    "rlvb": (
        ("c75174446d612dba15004beb0a78f55476c657eefaef8c3e43a8673c7bbe3e58", 0),
        ("bfe02f742fd09aa3be392db25e20fb0e1d670afd68f9f3116bd129d5e76fe781", 1),
        ("f637c4f7f594e6eeb1fe7d5e70d99beeaf775fe34ec311970459088e389933fd", 0),
        ("db214ce824f868e6f5b4d214a437ff250e784f90618a17bf0931b1a06d542b50", 0),
        ("1a70ecb076639ea04cd6cc6f3709000f412f1367c50af2f10a1c91cedabbdc35", 0),
    ),
}
