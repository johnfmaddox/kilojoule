"""Property models kiloJoule evaluates itself, for the property modules to
call: NASA's ideal-gas fits (:mod:`._nasa`), with CoolProp's below them for
some gases (:mod:`._nasa_coolprop`), and chemical equilibrium from
them (:mod:`._gibbs`), NASA's transport fits for dilute gases
(:mod:`._gas_transport`) and liquids CoolProp doesn't have
(:mod:`._liquids`). Not part of the API: use :mod:`kilojoule.idealgas`,
:mod:`kilojoule.realfluid` and :mod:`kilojoule.reactions`.
"""
