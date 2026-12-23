/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */
package org.jlab.utils.groups;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.TreeMap;

/**
 *
 * @author gavalian
 * @param <T> - indexed collection type
 */
public class IndexedList<T> {

    private static final Object NULL_SENTINEL = new Object();

    private static final class FastTable {
        final long[] keys;
        final Object[] vals;
        final int mask;
        final int size;

        FastTable(int cap, int size) {
            this.keys = new long[cap];
            this.vals = new Object[cap];
            this.mask = cap - 1;
            this.size = size;
        }

        private static int mixSlot(long k, int mask) {
            k ^= (k >>> 33);
            k *= 0xff51afd7ed558ccdL;
            k ^= (k >>> 33);
            return ((int) k) & mask;
        }

        Object getRaw(long code) {
            if (size == 0) return null;
            final long[] ks = this.keys;
            final Object[] vs = this.vals;
            final int m = this.mask;
            int slot = mixSlot(code, m);
            while (true) {
                Object v = vs[slot];
                if (v == null) return null;
                if (ks[slot] == code) return v;
                slot = (slot + 1) & m;
            }
        }
    }

    private static final FastTable EMPTY_TABLE = new FastTable(1, 0);

    private final Map<Long,T>  collection = new LinkedHashMap<Long,T>();
    private int                indexSize = 3;
    private volatile FastTable fastTable = null;
    private int                readsSinceWrite = 0;

    public IndexedList(){

    }

    public IndexedList(int indsize){
        this.indexSize = indsize;
    }

    private FastTable getOrBuildFastTable() {
        FastTable ft = this.fastTable;
        final int curSize = this.collection.size();
        if (ft != null && ft.size == curSize) {
            return ft;
        }
        return buildFastTable();
    }

    private synchronized FastTable buildFastTable() {
        final int curSize = this.collection.size();
        FastTable ft = this.fastTable;
        if (ft != null && ft.size == curSize) {
            return ft;
        }
        if (curSize == 0) {
            this.fastTable = EMPTY_TABLE;
            return EMPTY_TABLE;
        }
        int cap = 16;
        int minCap = curSize * 2 + 1;
        while (cap < minCap) cap <<= 1;
        FastTable tbl = new FastTable(cap, curSize);
        final long[] ks = tbl.keys;
        final Object[] vs = tbl.vals;
        final int m = tbl.mask;
        for (Map.Entry<Long, T> e : this.collection.entrySet()) {
            long code = e.getKey().longValue();
            Object val = e.getValue();
            if (val == null) val = NULL_SENTINEL;
            int slot = FastTable.mixSlot(code, m);
            while (vs[slot] != null) {
                slot = (slot + 1) & m;
            }
            ks[slot] = code;
            vs[slot] = val;
        }
        this.fastTable = tbl;
        return tbl;
    }

    public void add(T item, int... index){
        if(index.length!=this.indexSize){
            System.out.println("HashCollection:: error can not add item, inconsistency of index count.");
            return;
        }
        long code = hashCodeFast(index);
        synchronized (this) {
            this.collection.put(code, item);
            this.fastTable = null;
            this.readsSinceWrite = 0;
        }
    }

    private static long hashCodeFast(int[] index) {
        switch (index.length) {
            case 3:
                return (((long) index[0] & 0xFFFFL) << 48)
                     | (((long) index[1] & 0xFFFFL) << 32)
                     | (((long) index[2] & 0xFFFFL) << 16);
            case 4:
                return (((long) index[0] & 0xFFFFL) << 48)
                     | (((long) index[1] & 0xFFFFL) << 32)
                     | (((long) index[2] & 0xFFFFL) << 16)
                     |  ((long) index[3] & 0xFFFFL);
            case 2:
                return (((long) index[0] & 0xFFFFL) << 48)
                     | (((long) index[1] & 0xFFFFL) << 32);
            case 1:
                return (((long) index[0] & 0xFFFFL) << 48);
            default:
                return IndexGenerator.hashCode(index);
        }
    }

    public boolean hasItemByCode(long code) {
        FastTable ft = this.fastTable;
        if (ft != null && ft.size == this.collection.size()) {
            return ft.getRaw(code) != null;
        }
        if (++this.readsSinceWrite >= 32) {
            return buildFastTable().getRaw(code) != null;
        }
        return this.collection.containsKey(code);
    }

    @SuppressWarnings("unchecked")
    public T getItemByCode(long code) {
        FastTable ft = this.fastTable;
        if (ft != null && ft.size == this.collection.size()) {
            Object v = ft.getRaw(code);
            return (v == null || v == NULL_SENTINEL) ? null : (T) v;
        }
        if (++this.readsSinceWrite >= 32) {
            Object v = buildFastTable().getRaw(code);
            return (v == null || v == NULL_SENTINEL) ? null : (T) v;
        }
        return this.collection.get(code);
    }

    public boolean hasItem(int i0) {
        if (this.indexSize != 1) return false;
        return hasItemByCode(((long) i0 & 0xFFFFL) << 48);
    }

    public boolean hasItem(int i0, int i1) {
        if (this.indexSize != 2) return false;
        return hasItemByCode((((long) i0 & 0xFFFFL) << 48) | (((long) i1 & 0xFFFFL) << 32));
    }

    public boolean hasItem(int i0, int i1, int i2) {
        if (this.indexSize != 3) return false;
        return hasItemByCode((((long) i0 & 0xFFFFL) << 48) | (((long) i1 & 0xFFFFL) << 32) | (((long) i2 & 0xFFFFL) << 16));
    }

    public boolean hasItem(int i0, int i1, int i2, int i3) {
        if (this.indexSize != 4) return false;
        return hasItemByCode((((long) i0 & 0xFFFFL) << 48) | (((long) i1 & 0xFFFFL) << 32) | (((long) i2 & 0xFFFFL) << 16) | ((long) i3 & 0xFFFFL));
    }

    public boolean hasItem(int... index){
        if(index.length!=this.indexSize) return false;
        return hasItemByCode(hashCodeFast(index));
    }

    public T getItem(int i0) {
        if (this.indexSize != 1) return null;
        return getItemByCode(((long) i0 & 0xFFFFL) << 48);
    }

    public T getItem(int i0, int i1) {
        if (this.indexSize != 2) return null;
        return getItemByCode((((long) i0 & 0xFFFFL) << 48) | (((long) i1 & 0xFFFFL) << 32));
    }

    public T getItem(int i0, int i1, int i2) {
        if (this.indexSize != 3) return null;
        return getItemByCode((((long) i0 & 0xFFFFL) << 48) | (((long) i1 & 0xFFFFL) << 32) | (((long) i2 & 0xFFFFL) << 16));
    }

    public T getItem(int i0, int i1, int i2, int i3) {
        if (this.indexSize != 4) return null;
        return getItemByCode((((long) i0 & 0xFFFFL) << 48) | (((long) i1 & 0xFFFFL) << 32) | (((long) i2 & 0xFFFFL) << 16) | ((long) i3 & 0xFFFFL));
    }

    public T getItem(int... index){
        if(index.length!=this.indexSize) return null;
        return getItemByCode(hashCodeFast(index));
    }

    public void clear(){
        synchronized (this) {
            this.collection.clear();
            this.fastTable = null;
            this.readsSinceWrite = 0;
        }
    }
    public int  getIndexSize(){ return this.indexSize;}
    public Map<Long,T> getMap(){ return this.collection;}

    public void show(){
        for(Map.Entry<Long,T>  entry : this.collection.entrySet()){
            System.out.println(String.format("[%s] : ",
                    IndexGenerator.getString(entry.getKey())) + entry.getValue());
        }
    }

    /**
     * Index Generator class for generating a Long number out of
     * up to 4 indecies.
     */
    public static class IndexGenerator {

        static int[] byteShits = new int[]{48,32,16,0};

        public static long hashCode(int... indecies){
            long result = (long) 0;

            if (indecies.length > byteShits.length) {
                throw new IllegalArgumentException("# indices is larger than "+byteShits.length);
            }

            for(int loop = 0; loop < indecies.length; loop++){
                long patern = (((long) indecies[loop])&0x000000000000FFFF)<<IndexGenerator.byteShits[loop];
                result = (result | patern);
            }
            return result;
        }

        public static int getIndex(long hashcode, int order){
            int result = (int) (hashcode>>IndexGenerator.byteShits[order])&0x000000000000FFFF;
            return result;
        }

        public static String  getString(long hashcode){
            StringBuilder str = new StringBuilder();
            for(int loop = 0; loop <4; loop++){
                str.append(String.format("%5d", IndexGenerator.getIndex(hashcode, loop)));
            }
            return str.toString();
        }
    }
}
