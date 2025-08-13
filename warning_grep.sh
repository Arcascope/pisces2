#!/bin/bash
"$@" 2> >(grep -v -E '\+ptx85|\.cc|\.h|WARNING' >&2)