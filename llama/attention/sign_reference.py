"""Source-derived max for the Cerium attention comparator, in FP64."""
def native_maximum(a, b, g3, f3):
    difference = a - b
    last_f3_input = f3(g3(g3(difference))) / 1.1
    return (a + b + difference * f3(last_f3_input)) / 2
