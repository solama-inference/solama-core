import assert from 'node:assert/strict'
import {propose} from './rule.mjs'

assert.deepEqual(propose([]), [])
assert.deepEqual(propose([4]), [])
assert.deepEqual(propose([2, 3, 4]), [])
assert.deepEqual(propose([12, 7, 12]), [7, 12])
assert.deepEqual(propose([4, 4, 4, 4]), [4, 4])
assert.deepEqual(propose([3, 1, 5, 3, 1]), [5, 3])
assert.deepEqual(propose([9, 1, 9, 2, 9]), [2, 9])
assert.deepEqual(propose([3, 8, 4, 8, 3, 8]), [4, 8])
assert.deepEqual(propose([1, 2, 3, 4, 5, 1, 2]), [3])
assert.deepEqual(propose([1, 2, 3, 4, 1, 2, 3, 4]), [])
assert.deepEqual(propose([1, 2, 3, 4, 5, 1, 2, 3, 4]), [])
console.log('11 deterministic suffix tests passed')
