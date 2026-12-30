.. _dynasor:

Dynasor
=======

Dynasor speeds up reasoning models without training or fine-tuning by
adapting computation and stopping generation early. It provides an
OpenAI-compatible proxy with streaming responses.

.. note::

   The one-click server in the project README is incompatible with vLLM
   0.26.0: it imports vLLM APIs that are no longer available in that version.

For implementation details, see the
`Dynasor project README <https://github.com/snowflakedb/ArcticInference/tree/main/projects/dynasor>`_.
See also the `paper <https://arxiv.org/abs/2412.20993>`_ and
`blog post <https://hao-ai-lab.github.io/blogs/dynasor-cot/>`_.
